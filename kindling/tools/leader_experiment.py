"""Experiments on leaders.

  python tools/leader_experiment.py                  does losing a leader matter more than losing anyone else?
  python tools/leader_experiment.py --compare        learned plans against one fixed split
  python tools/leader_experiment.py --train 300      train the founders' instincts for N seconds (writes instincts.npz)

The main experiment: take a world at some year, copy it, strike down one person in each copy, and run all copies on
with the same dice. The gap between a copy and the untouched run is what that one person was worth to the settlement.
Leaders are compared with random grown people of the same settlement in the same world at the same moment. It runs in
the toy economy by default; --world real uses the assembled kindling.world at tier "test".
"""
import argparse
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
    make = jax.jit(jax.vmap(lambda k: tune(start(cfg, g, k), rate=0., hunch=.5)))

    @jax.jit
    def season(w, on):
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


def compare(n=16, years=16, seed0=500):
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
        print(f"{k:24s} people relative to fixed: median {np.median(v / base):.2f}, better on {(v > base).sum()} of {n}, per planet {np.round(v / base, 2)}")
    return out


def engine(world):
    """(begin(seeds) -> batched worlds, run(w, seasons) -> world and what each settlement looked like every season)."""
    def look(w):
        s, p = w.sites, w.ppl
        h = jnp.clip(s.head, 0)
        return {"pop": s.pop * s.alive, "fed": s.fed, "food": policy.food_weeks(w), "tree": jnp.where(s.head >= 0, p.rank[h], 0),
                "root": jnp.where(s.head >= 0, p.uid[p.root[h]], -1), "uid": s.uid, "warm": s.warm}

    if world in ("toy", "lean"):
        cfg, g = CFG, grid.make_grid(CFG.n_face)
        poor = .72 if world == "lean" else 1.               # lean: the same places with thinner soil and less game

        def begin_one(i):
            w = toy.make(cfg, g, jax.random.key(i), SITES, POP)
            w = w.replace(land=w.land.replace(soil=w.land.soil * poor), life=w.life.replace(game=w.life.game * poor))
            return lead.init(w, cfg, g)
        begin = jax.vmap(begin_one)
        weeks = lambda w: toy.run(w, cfg, g, 13)[0]
    else:
        from kindling import world as real          # sibling package; imported only when asked for
        cfg = TIERS["test"]
        # Plain arrays: a weakly typed leaf left by any package's init would make the year below compile twice.
        plain = lambda x: x if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else jnp.asarray(np.asarray(x))
        begin = lambda seeds: jax.tree.map(lambda *a: jnp.stack(a), *[jax.tree.map(plain, real.create(cfg, int(i))) for i in seeds])
        weeks = lambda w: (lambda r: r[0] if isinstance(r, tuple) else r)(real.run(w, cfg, 13))

    def run(w, seasons):
        def one(w, _):
            w = weeks(w)
            return w, look(w)
        return jax.lax.scan(one, w, None, length=seasons)
    return begin, run


def one_by_one(run, kill):
    """(grow, futures) as below, but one world and one year at a time. Under vmap every `cond` runs both sides, so the
    real world is far quicker this way, and only one small program has to be compiled."""
    year = jax.jit(lambda w: run(w, 4))
    strike = jax.jit(kill)
    stack = lambda *a: jnp.stack(a)
    pick = lambda w, i: jax.tree.map(lambda a: a[i], w)
    n = lambda w: w.step.shape[0]

    def grow(w, years):
        def alone(w):
            for _ in range(years):
                w = year(w)[0]
            return w
        return jax.tree.map(stack, *[alone(pick(w, i)) for i in range(n(w))])

    def futures(w, rows, years):
        def alone(w, row):
            w, seen = strike(w, row), []
            for _ in range(years):
                w, o = year(w)
                seen.append(jax.tree.map(np.asarray, o))
            return jax.tree.map(lambda *a: np.concatenate(a), *seen)
        planets = [[alone(pick(w, i), r) for r in rows[i]] for i in range(n(w))]
        return jax.tree.map(lambda *a: np.stack(a), *[jax.tree.map(lambda *a: np.stack(a), *p) for p in planets])
    return grow, futures


def experiment(world="toy", planets=24, batch=4, warm_years=10, after_years=6, places=3, controls=2, out=None):
    begin, run = engine(world)
    copies = places * (1 + controls) + 1

    def kill(w, row):
        hit = (jnp.arange(w.ppl.alive.shape[0]) == row)
        return w.replace(ppl=w.ppl.replace(alive=w.ppl.alive & ~hit, health=jnp.where(hit, 0., w.ppl.health)))

    if world == "real":
        g_, f_ = one_by_one(run, kill)
        grow, futures = lambda w: g_(w, warm_years), lambda w, rows: f_(w, rows, after_years)
    else:
        grow = jax.jit(jax.vmap(lambda w: run(w, warm_years * 4)[0]))
        futures = jax.jit(jax.vmap(jax.vmap(lambda w, row: run(kill(w, row), after_years * 4)[1], (None, 0))))
    rows, t0 = [], time.time()
    for b in range(0, planets, batch):
        w = grow(begin(jnp.arange(b, b + batch) + 9000))
        p, s = jax.tree.map(np.asarray, (w.ppl.replace(know=w.ppl.alive), w.sites))
        now = np.asarray(w.step)
        pick, meta = np.full((batch, copies), -1), {}
        for i in range(batch):
            rng = np.random.default_rng(b + i)
            grown = p.alive[i] & (now[i] - p.born[i] >= lead.GROWN)
            tall = np.where(s.alive[i] & (s.head[i] >= 0) & (s.pop[i] >= 12), p.rank[i][np.clip(s.head[i], 0, None)], -1)
            for j, site in enumerate(np.argsort(-tall, kind="stable")[:places]):
                if tall[site] < 8:
                    continue
                head = s.head[i][site]
                others = np.flatnonzero(grown & (p.site[i] == site) & (np.arange(len(grown)) != head))
                if len(others) < controls:
                    continue
                at = 1 + j * (1 + controls)
                pick[i, at:at + 1 + controls] = [head, *rng.choice(others, controls, replace=False)]
                meta[i, j] = (int(site), int(tall[site]), int(s.pop[i][site]), int(s.uid[i][site]),
                              [int(p.rank[i][r]) for r in pick[i, at + 1:at + 1 + controls]])
        f = jax.tree.map(np.asarray, futures(w, jnp.asarray(pick)))            # [planet, copy, season, site]
        for (i, j), (site, rank, pop, uid, r_other) in meta.items():
            same = f["uid"][i, :, :, site] == uid
            series = {k: np.where(same, f[k][i, :, :, site], 0.) for k in ("pop", "fed", "food", "warm", "tree")}
            gap = {k: np.abs(v - v[:1]) for k, v in series.items()}
            sign = {k: v - v[:1] for k, v in series.items()}
            at = 1 + j * (1 + controls)
            c = slice(at + 1, at + 1 + controls)
            rows.append({"planet": b + i, "site": site, "rank": rank, "pop": pop, "other_ranks": r_other,
                         "leader": {k: float(gap[k][at].mean()) for k in gap}, "other": {k: float(gap[k][c].mean()) for k in gap},
                         "leader_pop_change": float(sign["pop"][at, -4:].mean()), "other_pop_change": float(sign["pop"][c, -4:].mean()),
                         "leader_gap_by_season": gap["pop"][at].tolist(), "other_gap_by_season": gap["pop"][c].mean(0).tolist(),
                         "new_master": bool((np.where(same[at], f["root"][i, at, :, site], 0)[-1]) != f["root"][i, 0, -1, site])})
        print(f"{b + batch} planets, {len(rows)} settlements, {time.time() - t0:.0f}s", flush=True)
        if out:                                                     # a long run that dies still leaves its rows
            pathlib.Path(out).write_text(json.dumps(rows))
    report(rows)
    return rows


def report(rows):
    """Settlements on one planet are not independent, so resampling and sign flips are done by whole planets."""
    rng = np.random.default_rng(0)
    planet = np.array([r["planet"] for r in rows])
    ids = np.unique(planet)
    print(f"\n{len(rows)} settlements on {len(ids)} planets. Mean absolute gap from the untouched run over the following years:")
    for k in ("pop", "fed", "food", "warm", "tree"):
        a, b = np.array([r["leader"][k] for r in rows]), np.array([r["other"][k] for r in rows])
        if a.max() < 1e-6 and b.max() < 1e-6:
            print(f"  {k:5s} no gap in either")
            continue
        A, B = (np.array([x[planet == i].sum() for i in ids]) for x in (a, b))
        i = rng.integers(0, len(ids), (4000, len(ids)))
        ratio = A[i].sum(1) / np.maximum(B[i].sum(1), 1e-9)
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        flips = rng.choice([-1, 1], (4000, len(ids)))
        pval = (1 + (np.abs((flips * (A - B)).sum(1)) >= abs((A - B).sum())).sum()) / 4001
        print(f"  {k:5s} leader {a.mean():8.3f}   random adult {b.mean():8.3f}   ratio {a.mean() / max(b.mean(), 1e-9):.2f}"
              f" (95% {lo:.2f}..{hi:.2f})   leader's gap larger in {100 * ((a > b) + .5 * (a == b)).mean():.0f}%   p={pval:.4f}")
    print(f"  people after the last year, against the untouched run: leader gone {np.mean([r['leader_pop_change'] for r in rows]):+.2f},"
          f" random adult gone {np.mean([r['other_pop_change'] for r in rows]):+.2f}")
    print(f"  the settlement ends under a different top leader: {100 * np.mean([r['new_master'] for r in rows]):.0f}% of the time when its leader goes")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--train", type=float, default=0)
    a.add_argument("--fresh", action="store_true")
    a.add_argument("--rate", type=float, default=.004)
    a.add_argument("--compare", action="store_true")
    a.add_argument("--world", choices=["toy", "lean", "real"], default="toy")
    a.add_argument("--planets", type=int, default=24)
    a.add_argument("--batch", type=int, default=4, help="planets run side by side")
    a.add_argument("--before", type=int, default=10, help="years a planet lives before the leader is struck down")
    a.add_argument("--out", default=None, help="write per-settlement rows as JSON")
    a = a.parse_args()
    if a.train:
        train(a.train, resume=not a.fresh, rate=a.rate)
    elif a.compare:
        compare()
    else:
        experiment(a.world, a.planets, a.batch, a.before, out=a.out)
