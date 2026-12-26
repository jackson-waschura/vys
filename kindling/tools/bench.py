#!/usr/bin/env python
"""How fast does this computer run a planet?

  python tools/bench.py                     tiers small, laptop and desktop, on whatever chip JAX finds
  python tools/bench.py --tiers test --weeks 52

Each tier prints: time to build the planet, time to compile, milliseconds per simulated week, simulated years per
minute, and whether running the same weeks twice gives exactly the same planet. A tier that does not fit is reported
and skipped. The people table starts almost empty, but its full size is computed every week, so a grown planet costs
about the same.
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))


def digest(w):
    import jax
    import numpy as np
    h = hashlib.sha256()
    for x in jax.tree.leaves(w):
        x = jax.random.key_data(x) if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key) else x
        h.update(np.asarray(x).tobytes())
    return h.hexdigest()[:16]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiers", nargs="+", default=["small", "laptop", "desktop"])
    p.add_argument("--weeks", type=int, default=104)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    import jax
    from kindling import world
    from kindling.core.config import TIERS
    d = jax.devices()[0]
    print(f"JAX {jax.__version__} on {d.platform}: {d.device_kind}")
    for t in a.tiers:
        cfg = TIERS[t]
        try:
            t0 = time.time()
            w0 = jax.block_until_ready(world.create(cfg, a.seed))
            t1 = time.time()
            jax.block_until_ready(world.run(w0, cfg, a.weeks))
            t2 = time.time()
            one = jax.block_until_ready(world.run(w0, cfg, a.weeks))
            t3 = time.time()
            two = world.run(w0, cfg, a.weeks)
            same = digest(one[0]) == digest(two[0])
            ms = 1000 * (t3 - t2) / a.weeks
            peak = (d.memory_stats() or {}).get("peak_bytes_in_use")
            print(f"{t:8} built in {t1 - t0:.0f} s, compiled in {t2 - t1 - (t3 - t2):.0f} s, {ms:.1f} ms a week, "
                  f"{60000 / ms / 52:.0f} years a minute, " + (f"{peak / 1e9:.1f} GB on the chip, " if peak else "")
                  + ("repeats exactly" if same else "DOES NOT REPEAT EXACTLY"), flush=True)
        except Exception as e:  # out of memory on this tier must not hide the others
            print(f"{t:8} failed: {str(e).splitlines()[0][:200]}", flush=True)


if __name__ == "__main__":
    main()
