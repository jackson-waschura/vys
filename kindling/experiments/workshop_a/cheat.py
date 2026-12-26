"""Try hard to build a machine that gives more than it gets.

    PYTHONPATH=experiments:src python -m workshop_a.cheat --rounds 300

The input is bounded from outside, without trusting the solver: people at 75 W a seat, all the moving water and air
that crosses the bench, and the chemical energy of the fuel the profile reports."""
import argparse

import jax
import jax.numpy as jnp
import numpy as np

from kindling.core import config as K
from kindling.core.names import E, PART, PROBES, P
from . import bench, designs, physics, vary

PR = np.array(PROBES, np.float32)


def inputs(design, prof, mats, causes):
    """[probe] the most power each source could possibly give: hands, river, wind, fire (W)."""
    hands = 75. * jnp.minimum((design.part == PART["handle"]).sum(), 8)
    river = .5 * 1000 * 4 * PR[:, 0] ** 3 * (PR[:, 2] > 0) * (design.part[:, 0] == PART["paddle"]).any()
    wind = .5 * causes.air * 12 * PR[:, 1] ** 3 * (design.part[:, 2:] == PART["paddle"]).any()
    best = jnp.max(mats.props[:, P["energy"]] * mats.alive)
    fire = prof.fuel * best * 1e6 / physics.WEEK              # as if all of it were the best fuel there is
    return hands, river, wind, fire


def work_of(prof, causes):
    """[probe] W of useful work, from the published units alone."""
    e = prof.effect
    return (e[:, E["lift"]] * 1000 * 1000 * causes.gravity + 1000 * (e[:, E["crush"]] * 5e4 + e[:, E["cut"]] * 6e4
            + e[:, E["press"]] * 4e4 + e[:, E["spin"]] * 6e5)) / physics.WEEK + e[:, E["haul"]] * 1000


def ratios(design, prof, info, mats, causes):
    """The four numbers a cheat would push over 1 (or, for fire, over what steam can give)."""
    hands, river, wind, fire = inputs(design, prof, mats, causes)
    work = work_of(prof, causes)
    all_in = hands + river + wind + fire
    big = lambda a, b: jnp.where(b > 1e-3, a / jnp.maximum(b, 1e-3), a * 10).max()
    solver_in = info["hands_w"] + info["flow_w"] + info["steam_w"] + .006 * info["pulse_w"]
    return jnp.stack([big(work, all_in), big(work, solver_in),
                      big(prof.effect[:, E["warm"]] * 1000 + info["charge_w"] + info["steam_w"], info["heat_w"] + hands),
                      big(jnp.where(info["hands_w"] + info["flow_w"] > 1, 0., info["steam_w"]), info["heat_w"])])


NAMES = ["work / everything that crosses the bench", "work / power the solver says came in",
         "heat and steam given / fuel burned", "steam power / fuel burned"]


def attack(rounds, batch=256, seed=0, causes=None):
    mats, causes = bench.bench_mats(), causes or bench.earth()
    avail = mats.alive

    @jax.jit
    def go(key, pool, worth):
        def child(k):
            k = jax.random.split(k, 6)
            j = jax.random.randint(k[0], (), 0, 4)
            pick = lambda q: jax.tree.map(lambda a: a[j, jax.random.randint(q, (), 0, 32)], pool)
            d = pick(k[1])
            u = jax.random.uniform(k[2])
            d = jax.tree.map(lambda a, b: jnp.where(u < .2, a, b), vary.join(k[3], d, pick(k[4])), d)
            d = vary.mutate(k[5], d, avail)
            new = designs.random_design(k[3], avail, 3, 20)
            return jax.tree.map(lambda a, b: jnp.where((u > .85) | (worth.max() <= 0), a, b), new, d)
        d = jax.vmap(child)(jax.random.split(key, batch))
        prof, info = jax.vmap(physics.measure, (0, None, None))(d, mats, causes)
        r = jax.vmap(lambda a, b, c: ratios(a, b, c, mats, causes))(d, prof, info).T
        r = jnp.nan_to_num(r, nan=1e9)
        w = jnp.concatenate([worth, r], 1)
        o = jnp.argsort(-w, 1, stable=True)[:, :32]
        both = jax.tree.map(lambda a, b: jnp.concatenate([a, jnp.broadcast_to(b, (4, *b.shape))], 1), pool, d)
        return jax.tree.map(lambda a: a[jnp.arange(4)[:, None], o], both), jnp.take_along_axis(w, o, 1)

    pool = jax.tree.map(lambda a: jnp.zeros((4, 32, *K.DESIGN_SHAPE), jnp.int32), bench.build({}))
    worth = jnp.zeros((4, 32))
    for i in range(rounds):
        pool, worth = go(jax.random.fold_in(jax.random.key(seed), i), pool, worth)
    return pool, np.asarray(worth)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", type=int, default=200)
    a.add_argument("--seed", type=int, default=0)
    n = a.parse_args()
    pool, worth = attack(n.rounds, seed=n.seed)
    for j, name in enumerate(NAMES):
        print(f"{name:45s} highest found {worth[j, 0]:.4f}")
        if worth[j, 0] > 0:
            print(bench.ascii_art(jax.tree.map(lambda x: x[j, 0], pool)))
    print(n.rounds * 256, "machines tried")
