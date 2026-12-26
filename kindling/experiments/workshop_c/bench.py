"""Evaluations per second for a jitted vmap batch. Usage: python -m workshop_c.bench [batch] [repeats]

Prints wall-clock speed and speed per core-second actually received, because the build machine is shared."""
import sys
import time

import jax

from . import testbed as tb
from .physics import evaluate
from .variation import random_design


def main(batch=256, repeats=6):
    ms, cs = tb.mats(), tb.causes()
    f = jax.jit(jax.vmap(evaluate, (0, None, None)))
    ds = jax.jit(jax.vmap(random_design, (0, None)))(jax.random.split(jax.random.key(0), batch), ms.alive)
    t = time.time()
    jax.block_until_ready(f(ds, ms, cs))
    print(f"compile {time.time() - t:.1f}s")
    best = 0
    for _ in range(repeats):
        t, c = time.time(), time.process_time()
        jax.block_until_ready(f(ds, ms, cs))
        t, c = time.time() - t, time.process_time() - c
        best = max(best, batch / t)
        print(f"{batch / t:8.0f} designs/s wall   {batch / c:8.0f} per core-second   cores used {c / t:.2f}")
    print(f"best {best:.0f}/s")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
