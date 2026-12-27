"""Compile the simulation for the browser.

    python tools/build_web_sim.py --tier phone                  -> viewer/sim/kindling.{wasm,bin,json}
    python tools/build_web_sim.py --tier 48,4096,128,96,32,4    n_face,people,sites,designs,protos,invent_every
    python tools/build_web_sim.py --bench                       also time it in Node on this machine

Run it again whenever anything under src/kindling that `world.step` or `history.observe` uses has changed. kindling.bin is
kindling.wasm gzipped, which is what the browser downloads; kindling.json says where every field lies in memory. It
needs clang with wasm-ld, or `uv pip install ziglang`. An operation the compiler does not know stops the build by name.
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(ROOT / "src"))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--tier", default="phone")
    a.add_argument("--out", default=str(ROOT / "viewer/sim"))
    a.add_argument("--packages", action="store_true", help="chain the packages even if kindling.world has a step")
    a.add_argument("--debug", action="store_true", help="keep function names, the C source and the tables")
    a.add_argument("--bench", action="store_true")
    a.add_argument("--check", action="store_true", help="only say whether the built module is older than the source")
    a.add_argument("--seed", type=int, default=4)
    a.add_argument("--years", type=int, default=5)
    a = a.parse_args()
    from kindling.core.config import Cfg
    from kindling.web import ir, sim
    if a.check:
        try:
            old = json.loads((Path(a.out) / "kindling.json").read_text()).get("fingerprint") != sim.fingerprint()
        except FileNotFoundError:
            old = True
        print("out of date: run tools/build_web_sim.py" if old else "up to date")
        sys.exit(int(old))
    cfg = sim.TIERS[a.tier] if a.tier in sim.TIERS else Cfg(*map(int, a.tier.split(",")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    try:
        m, info = sim.module(cfg, whole=not a.packages)
    except ir.Unsupported as e:
        sys.exit(f"build_web_sim: {e}")
    from kindling.economy.needs import OPEN_FIRE
    info["book"]["open_fire"] = OPEN_FIRE            # what viewer/sim/book.js calls a furnace must be hotter
    print(f"{cfg}\nrules from {info['source']}: {', '.join(info['packages'])}; read in {time.time() - t:.0f} s", flush=True)
    t = time.time()
    lay = m.build(out / "kindling.wasm", names=a.debug, meta=info)
    if not a.debug:
        for s in ("c", "s"):
            (out / f"kindling.{s}").unlink(missing_ok=True)
    raw = (out / "kindling.wasm").read_bytes()
    (out / "kindling.bin").write_bytes(gzip.compress(raw, 9, mtime=0))
    print(f"compiled in {time.time() - t:.0f} s: {len(raw) / 1e6:.2f} MB, {(out / 'kindling.bin').stat().st_size / 1e6:.2f} MB gzipped, "
          f"of which {lay['constants'] / 1e6:.2f} MB tables; uses {lay['memory'] / 1e6:.1f} MB of memory besides", flush=True)
    if a.bench:
        subprocess.run(["node", str(ROOT / "tests/web_sim.mjs"), "bench", str(out), str(a.seed), str(a.years)], check=True)


if __name__ == "__main__":
    main()
