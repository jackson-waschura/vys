"""Blind variation and selection on the workshop's measurements.

    PYTHONPATH=experiments:src python -m workshop_a.search --seconds 60 --out DIR

Starts from heaps of two or three random blocks. Every child is a parent with a few blind changes, or two parents
pushed together. Children are kept if they do more of some effect in some weather than those kept so far, with and
without people pushing. The search is told nothing about which parts make sense together.
"""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from kindling.core.names import EFFECTS, PART
from kindling.core.state import Design
from . import designs, physics, vary

ENVS = {0: "still", 1: "gentle river", 2: "fast river", 3: "fresh wind", 4: "gale", 6: "frost"}
ELITES = 6
BANDS = [500, 700, 900, 1100, 1300, 1500]      # C, how hot a charge must get to count there; hotter also scores more
N_EH = 8 * len(ENVS) + len(BANDS)
N_NICHE = N_EH * 2


def scores(design, prof):
    """[niches] worth of a design in every (effect, weather, needs hands or not) niche; 0 where it does not qualify."""
    good = prof.effect[jnp.array(list(ENVS))] / physics.UNIT                       # [weather, effect]
    heat = prof.effect[0, 4] / physics.UNIT[4] * (prof.temp[0] >= jnp.array(BANDS)) * (prof.temp[0] / 1000) ** 3 * 4
    good = jnp.concatenate([good.reshape(-1), heat])
    cost = 1 + .3 * prof.crew + prof.mass.sum() / 4000 + .04 * (design.part > 0).sum()
    s = jnp.log1p(good) * prof.ok * (1 - prof.burst) * prof.life / (prof.life + 40) / cost ** .5
    s = jnp.where(good > .3, s, 0.)
    hands = (design.part == PART["handle"]).any()
    return jnp.concatenate([jnp.where(hands, 0., s), jnp.where(hands, s, 0.)])


def make_round(mats, causes, avail, batch):
    def child(key, archive, worth):
        k = jax.random.split(key, 6)
        pick = lambda k1, k2: jax.tree.map(lambda a: a[_niche(k1, worth), jax.random.randint(k2, (), 0, ELITES)], archive)
        one, two = pick(k[0], k[1]), pick(k[2], k[1])
        u = jax.random.uniform(k[3])
        d = jax.tree.map(lambda a, b: jnp.where(u < .22, a, b), vary.join(k[4], one, two), one)
        d = vary.mutate(k[5], d, avail)
        new = designs.random_design(k[4], avail, 2, 3)
        return jax.tree.map(lambda a, b: jnp.where((u > .97) | ~(one.part > 0).any(), a, b), new, d)

    def _niche(k, worth):
        some = worth.max(-1) > 0
        return jax.random.categorical(k, jnp.where(some | ~some.any(), 0., -jnp.inf))

    def one_round(key, archive, worth):
        d = jax.vmap(child, (0, None, None))(jax.random.split(key, batch), archive, worth)
        prof, info = jax.vmap(physics.measure, (0, None, None))(d, mats, causes)
        s = jax.vmap(scores)(d, prof).T                                            # [niche, batch]
        # keep the best few per niche; equal scores are the same thing twice
        allw = jnp.concatenate([worth, s], 1)
        order = jnp.argsort(-allw, axis=1, stable=True)
        srt = jnp.take_along_axis(allw, order, 1)
        dup = jnp.concatenate([jnp.zeros((srt.shape[0], 1), bool), jnp.abs(srt[:, 1:] - srt[:, :-1]) < 1e-3], 1)
        o2 = jnp.argsort(jnp.where(dup, 0., -srt), axis=1, stable=True)[:, :ELITES]
        keep, w = jnp.take_along_axis(order, o2, 1), jnp.take_along_axis(jnp.where(dup, 0., srt), o2, 1)
        row = jnp.arange(srt.shape[0])[:, None]
        put = lambda a, b: jnp.where((keep < ELITES)[..., None, None, None], a[row, jnp.minimum(keep, ELITES - 1)],
                                     b[jnp.maximum(keep - ELITES, 0)])
        steam = info["steam_w"].max(-1)
        saw = dict(steam=steam.max(), hot=(prof.temp * prof.ok[:, None]).max(), best=jnp.argmax(steam),
                   valid=jax.vmap(designs.is_valid)(d).mean(), ok=prof.ok.mean())
        return jax.tree.map(put, archive, d), w, saw, jax.tree.map(lambda a: a[jnp.argmax(steam)], d)

    return jax.jit(one_round)


def search(mats, causes, avail, seconds=60, batch=256, seed=0, log=True, rounds=None, step=None):
    shape = (N_NICHE, ELITES, 6, 5, 4)
    archive = Design(*(jnp.zeros(shape, jnp.int32) for _ in range(3)))
    worth = jnp.zeros((N_NICHE, ELITES))
    step = step or make_round(mats, causes, avail, batch)
    key = jax.random.key(seed)
    jax.block_until_ready(step(key, archive, worth))                               # compile outside the clock
    t0, n, marks, last = time.time(), 0, [], 0.
    while (time.time() - t0 < seconds) if rounds is None else n < rounds:
        archive, worth, saw, d = step(jax.random.fold_in(key, n), archive, worth)
        n += 1
        if n % 20 == 0 or n < 4:
            w = np.asarray(worth.max(-1))
            marks.append(dict(evals=n * batch, t=round(time.time() - t0, 1), filled=int((w > 0).sum()), total=float(w.sum()),
                              fire_work=bool((w[jnp.array([0, 1, 5, 6, 7])] > 0).any()),
                              hottest=float(saw["hot"]), ok=float(saw["ok"])))
            if log and time.time() - last > 8:
                last = time.time()
                print(marks[-1], flush=True)
    return archive, worth, marks, n * batch


def niche_name(i):
    e, who, j = list(ENVS.values()), "with" if i >= N_EH else "no", i % N_EH
    what = f"{EFFECTS[j % 8]} | {e[j // 8]}" if j < 8 * len(e) else f"smelt over {BANDS[j - 8 * len(e)]} C | still"
    return f"{what} | {who} hands"


def gallery(mats, causes, archive, worth, out):
    """The best machine for each effect in still air, in moving water or wind, with and without hands: picture and words."""
    from . import bench, draw
    w = np.asarray(worth[:, 0])
    wanted, seen, ids = [], set(), []
    for who in (0, 1):
        for j in [N_EH - 1 - b for b in range(len(BANDS))] + [e * 8 + k for k in (0, 1, 2, 5, 6, 7, 3, 4) for e in (0, 2, 4)]:
            wanted.append(who * N_EH + j)
    hot = {0: False, 1: False}
    for i in wanted:
        who, j = divmod(i, N_EH)
        same = np.asarray(archive.part[i, 0]).tobytes()
        if w[i] <= 0 or same in seen or (j >= N_EH - len(BANDS) and hot[who]) or (who and (j < N_EH - len(BANDS)) and j >= 8):
            continue
        hot[who] |= j >= N_EH - len(BANDS)
        seen.add(same)
        ids.append(i)
    d = jax.tree.map(lambda a: a[jnp.array(ids), 0], archive)
    prof, info = jax.tree.map(np.asarray, jax.jit(jax.vmap(physics.measure, (0, None, None)))(d, mats, causes))
    d = jax.tree.map(np.asarray, d)
    items, text = [], []
    for n, i in enumerate(ids):
        one, p = jax.tree.map(lambda a: a[n], d), jax.tree.map(lambda a: a[n], prof)
        j = i % N_EH
        env = list(ENVS)[j // 8] if j < 8 * len(ENVS) else 0
        does = ", ".join(f"{EFFECTS[e]} {p.effect[env, e]:.2g}" for e in np.argsort(-p.effect[env] / physics.UNIT)[:3]
                         if p.effect[env, e] > physics.UNIT[e])
        src = f"hands {info['hands_w'][n, env]:.0f} W, flow {info['flow_w'][n, env]:.0f} W, steam {info['steam_w'][n, env]:.0f} W"
        items.append((one, np.where(info["turns"][n], info["tax"][n], info["sax"][n]), f"{niche_name(i)}\n{does}\n{src}"))
        text.append(f"## {niche_name(i)}   ({src})\n{bench.ascii_art(one)}\n{designs.describe(one, p, mats)}\n")
    draw.sheet(items).save(f"{out}/gallery.png")
    open(f"{out}/gallery.txt", "w").write("\n".join(text))


def main():
    from . import bench
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--trials", type=int, default=0)
    a = ap.parse_args()
    mats, causes = bench.bench_mats(), bench.earth()
    avail = mats.alive.at[jnp.array([2, 3])].set(False)
    if a.raw:                                      # only what lies about on the ground: no metals, no glass
        avail = avail.at[jnp.array([bench.MAT["soft metal"], bench.MAT["hard metal"], bench.MAT["glassy stone"]])].set(False)
    if a.trials:
        step = make_round(mats, causes, avail, 256)
        for s in range(a.trials):
            *_, w, marks, n = search(mats, causes, avail, seed=100 + s, rounds=a.rounds or 160, log=False, step=step)
            first = next((m["evals"] for m in marks if m["fire_work"]), None)
            hot = float(max(m["hottest"] for m in marks))
            print(f"seed {100 + s}: {n} tried, {marks[-1]['filled']} niches, hottest {hot:.0f} C, "
                  f"fire first does mechanical work without hands after {first}", flush=True)
        return
    archive, worth, marks, n = search(mats, causes, avail, a.seconds, seed=a.seed, rounds=a.rounds)
    w = np.asarray(worth[:, 0])
    print(f"{n} machines tried in {marks[-1]['t']} s, {int((w > 0).sum())} of {N_NICHE} niches filled")
    best = jax.tree.map(lambda x: x[:, 0], archive)
    prof, info = jax.jit(jax.vmap(physics.measure, (0, None, None)))(best, mats, causes)
    prof, info, best = jax.tree.map(np.asarray, (prof, info, best))
    cell = lambda t, i: jax.tree.map(lambda x: x[i], t)
    for i in range(N_NICHE):
        if w[i] > 0:
            j = i % N_EH
            p, e = (list(ENVS)[j // 8], j % 8) if j < 8 * len(ENVS) else (0, 4)
            print(f"{niche_name(i):38s} {prof.effect[i, p, e]:9.3f}  {prof.temp[i, p]:5.0f} C  blocks {int((best.part[i] > 0).sum()):2d}  "
                  f"steam {info['steam_w'][i, p]:5.0f} W  flow {info['flow_w'][i, p]:5.0f} W  crew {prof.crew[i]:.2f}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        np.savez_compressed(f"{a.out}/archive.npz", part=archive.part, orient=archive.orient, mat=archive.mat, worth=worth)
        gallery(mats, causes, archive, worth, a.out)
        json.dump(marks, open(f"{a.out}/marks.json", "w"))
    return archive, worth


if __name__ == "__main__":
    main()
