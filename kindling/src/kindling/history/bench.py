"""What recording costs: python -m kindling.history.bench <tier> <years> [1 for a profile] [world for the real planet]

Compares the same seasons run bare and recorded, and says where the writer thread's time goes. Without `world` it uses the
stand-in, whose fields are noisier in some ways and plainer in others than the real planet's.
"""
import cProfile
import pstats
import shutil
import sys
import tempfile
import time
import jax
from ..core.config import TIERS
from . import Recorder, Recording, replay, standin
from .observe import own
from .recorder import default_step


def main(tier="test", years=10, detail=0, what="standin"):
    cfg, n = TIERS[tier], int(years) * 4
    if what == "world":
        from .. import world
        f, w = default_step(cfg), world.create(cfg, 3)
    else:
        f, w = standin.step_fn(cfg), standin.create(cfg, 3, cfg.max_people // 2)
    bare = jax.jit(lambda w: jax.lax.scan(lambda w, _: (f(w), None), w, None, 13)[0], donate_argnums=0)
    x = jax.block_until_ready(bare(own(w)))
    clock = lambda: (time.perf_counter(), time.process_time())
    diff = lambda a: tuple((y - z) / n * 1e3 for y, z in zip(clock(), a))
    t = clock()
    for _ in range(n):
        x = bare(x)
    jax.block_until_ready(x)
    t_bare = diff(t)
    out = tempfile.mkdtemp(prefix="kindling-bench-")
    r = Recorder(w, cfg, out, step_fn=f, apply_fn=standin.apply_fn)
    r.run(13)
    r.flush()
    prof, write, busy = cProfile.Profile(), r._write, [0.]

    def timed(*a):
        jax.block_until_ready(a[1:])
        s = time.thread_time()
        if int(detail):
            prof.enable()
        write(*a)
        prof.disable()
        busy[0] += time.thread_time() - s
    r._q.put(None)
    r._writer.join()
    r._q.task_done()
    r._writer = type(r._writer)(target=r._work, args=(r._q, timed), daemon=True)
    r._writer.start()
    t = clock()
    r.run_frames(n)
    jax.block_until_ready(r.world)
    t_sim = diff(t)
    r.close()
    t_all = diff(t)
    print(f"{what} {tier}, {cfg.n_cells} cells, {n} frames, ms per frame (wall / cpu)")
    print("  bare %.1f / %.1f   recorded %.1f / %.1f   with final flush %.1f / %.1f" % (*t_bare, *t_sim, *t_all))
    print(f"  writer thread cpu {busy[0] / n * 1e3:.1f}   simulation held up by writer {r.stalled / n * 1e3:.1f}")
    R = Recording(out)
    size = R.size()
    print(f"  bytes per frame: chunks {size['chunk'] / len(R):.0f} (raw {R.frame(-1).bytes.size + 132 * len(R.frame(-1).sites) + 40 * len(R.frame(-1).cast)}), "
          f"json {sum(size[k] for k in ('events', 'cast', 'sites', 'designs', 'peoples', 'manifest')) / len(R):.0f}, all without checkpoints "
          f"{(sum(size.values()) - size['ckpt']) / len(R):.0f}; one checkpoint {size['ckpt'] / len(list((R.dir / 'ckpt').iterdir())) / 1e6:.2f} MB")
    t = time.perf_counter()
    cold = Recording(out)
    for i in range(0, len(cold), 16):
        cold.frame(i)
    print(f"  decode one chunk {(time.perf_counter() - t) / len(R.manifest['chunks']) * 1e3:.0f} ms")
    t = time.perf_counter()
    replay(out, R.step(len(R) - 1) - 1, f, standin.apply_fn)
    print(f"  exact replay {(R.step(len(R) - 1) - 1) % 130} steps past a checkpoint: {time.perf_counter() - t:.2f} s")
    shutil.rmtree(out)
    if int(detail):
        pstats.Stats(prof).sort_stats("tottime").print_stats(14)


if __name__ == "__main__":
    main(*sys.argv[1:])
