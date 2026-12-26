"""Evaluations per second in a jitted batch of 256. Prints wall and CPU time, since the machine is shared."""
import os
import time
import jax
import jax.numpy as jnp
from .gen import mutate, random_design
from .physics import evaluate
from .testmats import causes, mats


def main(batch=256, rounds=20):
    m, c = mats(), causes()
    key = jax.random.key(0)
    D = jax.jit(jax.vmap(lambda k: random_design(k, m.alive, 24)))(jax.random.split(key, batch))
    f = jax.jit(jax.vmap(evaluate, (0, None, None)))
    t = time.time(); jax.block_until_ready(f(D, m, c)); print(f"first call {time.time() - t:.1f} s")
    walls = []
    c0, t0 = time.process_time(), time.time()
    for _ in range(rounds):
        t = time.time(); jax.block_until_ready(f(D, m, c)); walls.append(time.time() - t)
    wall, cpu = time.time() - t0, time.process_time() - c0
    print(f"mean {rounds * batch / wall:.0f}/s, best round {batch / min(walls):.0f}/s, CPU {cpu / rounds / batch * 1e3:.3f} ms per design "
          f"({cpu / wall:.1f} cores busy), load {os.getloadavg()[0]:.1f}")


if __name__ == "__main__":
    main()
