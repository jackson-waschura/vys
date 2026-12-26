#!/usr/bin/env python
"""Run a planet from the command line and record it.

  python tools/play.py --seed 7 --tier small --years 300 --out runs/x
  python tools/play.py --seed 7 --cause tilt=48 --cause sun=1.2 --years 100 --out runs/tilted
  python tools/play.py --resume runs/x --years 100
  python tools/play.py --branch runs/x --at-year 120 --action '{"type":"meteor","cell":812,"radius_km":40,"amount":1}' --years 80 --out runs/x-meteor
  python tools/play.py --info runs/x        what happened, best stories first
  python tools/play.py --verify runs/x      rerun it all and check that every frame comes out bit for bit

Ctrl-C stops cleanly; the recording stays valid and --resume carries on. A running recording can already be watched.
--standin records a make-believe world (random numbers, not the simulation) for trying out the viewer.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))

YEAR = 52


def info(path, n=25):
    from kindling.history import Recording
    r = Recording(path)
    m = r.manifest
    s = m["summary"]
    years = (len(r) - 1) * m["steps_per_frame"] / YEAR
    print(f"{m['title']} (seed {m['seed']}): {years:.0f} years, {len(r)} frames, {sum(r.size().values()) / 1e6:.1f} MB")
    if m["planet_text"]:
        print(m["planet_text"])
    if m["branch"]:
        print(f"branched from {m['branch']['of']} in year {m['branch']['step'] // YEAR + 1}: {json.dumps(m['branch']['action'])}")
    if m["bad_numbers"]:
        print(f"WARNING: {m['bad_numbers']} NaN or infinite values were seen in the world")
    marks = [round(i * (len(r) - 1) / 10) for i in range(11)]
    for k in ("pop", "sites", "machines", "power"):
        print(f"  {k:9}" + "".join(f"{s[k][i]:>9.0f}" for i in marks))
    alive = [p for p in r.peoples.values() if p["ended_step"] is None]
    print(f"  {len(r.designs)} designs, {len(m['mats'])} materials, {len(r.peoples)} peoples ({len(alive)} left), {len(r.events)} events"
          + (f", {m['events_dropped']} minor ones left out" if m["events_dropped"] else ""))
    best = sorted(sorted(r.events, key=lambda e: -e["score"])[:n], key=lambda e: e["step"])
    for e in best:
        print(f"  {e['score']:.2f}  {e['text']}")


def drive(rec, steps, quiet):
    """Run and keep one line of progress; prints the best new event now and then."""
    from kindling.core.config import STEPS_PER_SEASON
    end, start, first, t0, told = rec.step + steps, rec.step, rec.n_frames, time.time(), len(rec.book.events)
    shown = t0
    tty = sys.stdout.isatty()
    try:
        while rec.step < end:
            rec.run(min(STEPS_PER_SEASON, end - rec.step))
            now = time.time()
            if quiet or now - shown < (1 if tty else 10):
                continue
            shown = now
            done = max(rec.n_frames - 1, 0) * STEPS_PER_SEASON      # what has reached the files, not what is queued
            speed = (rec.n_frames - first) * STEPS_PER_SEASON / (now - t0)
            s = {k: v[-1] for k, v in rec.manifest["summary"].items() if v}
            left = f"{(end - rec.step0 - done) / speed / 60:.1f} min left" if speed > 0 else "compiling"
            line = (f"year {done // YEAR + 1:4}  {s.get('pop', 0):6.0f} people  {s.get('sites', 0):4.0f} sites  "
                    f"{s.get('machines', 0):5.0f} machines  {speed:6.1f} weeks/s  {left}")
            news = max(rec.book.events[told:], key=lambda e: e["score"], default=None)
            told = len(rec.book.events)
            print(("\r\033[K" if tty else "") + (news["text"] + "\n" if news and news["score"] > .4 else "") + line,
                  end="" if tty else "\n", flush=True)
    except KeyboardInterrupt:
        print("\nstopping")
    t = time.time()
    rec.close()
    took = time.time() - t0
    print(f"\n{rec.n_frames} frames in {rec.dir}, {took:.0f} s ({(rec.step - start) / took:.1f} weeks/s with compiling), "
          f"last flush {time.time() - t:.1f} s, waited for disk {rec.stalled:.1f} s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tier", default="small", help="test, small, laptop, desktop or full")
    p.add_argument("--years", type=float, default=100)
    p.add_argument("--out", type=Path)
    p.add_argument("--cause", action="append", default=[], metavar="NAME=VALUE", help="override one of the planet's causes")
    p.add_argument("--checkpoint-years", type=float, default=2.5)
    p.add_argument("--keep", type=int, default=96, help="how many checkpoints to keep")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--standin", action="store_true", help="make-believe world, not the simulation")
    m = p.add_mutually_exclusive_group()
    m.add_argument("--resume", type=Path, metavar="RUN")
    m.add_argument("--branch", type=Path, metavar="RUN")
    m.add_argument("--info", type=Path, metavar="RUN")
    m.add_argument("--verify", type=Path, metavar="RUN")
    p.add_argument("--at-year", type=float, help="with --branch: years since the start of the recording")
    p.add_argument("--action", type=json.loads, help="with --branch: a god action as JSON")
    a = p.parse_args()

    if a.info:
        return info(a.info)
    from kindling.core.config import TIERS, Cfg
    from kindling.history import Recorder, branch, resume, standin, store, verify
    old = a.resume or a.branch or a.verify
    fns = {}
    if old:
        run = store.read_json(old / "run.json") or sys.exit(f"no recording in {old}")
        cfg = Cfg(**run["cfg"])
        a.standin = "stand-in" in store.read_json(old / "manifest.json")["title"]
    else:
        cfg = TIERS.get(a.tier) or sys.exit(f"unknown tier {a.tier}; choose from {', '.join(TIERS)}")
    if a.standin:
        fns = dict(step_fn=standin.step_fn(cfg), apply_fn=standin.apply_fn)
    opts = dict(ckpt_every=max(1, round(a.checkpoint_years * 4)), ckpt_keep=a.keep)
    steps = round(a.years * YEAR)

    if a.verify:
        t = time.time()
        print(f"{verify(a.verify, **fns)} frames came out bit for bit the same ({time.time() - t:.0f} s)")
        return
    if a.resume:
        rec = resume(a.resume, **fns, **opts)
    elif a.branch:
        if a.at_year is None or a.out is None:
            p.error("--branch needs --at-year and --out")
        step0 = store.read_json(a.branch / "manifest.json")["step0"]
        rec = branch(a.branch, step0 + round(a.at_year * YEAR), a.action, a.out, **fns, **opts)
    else:
        if a.out is None:
            p.error("--out is needed")
        if (a.out / "manifest.json").exists():
            sys.exit(f"{a.out} already holds a recording; choose another directory or use --resume {a.out}")
        over = {k: float(v) for k, v in (c.split("=", 1) for c in a.cause)}
        text = title = ""
        if a.standin:
            w, title = standin.create(cfg, a.seed), "A stand-in, not a simulated planet"
        else:
            try:
                from kindling import planet, world
                create = world.create
            except (ImportError, AttributeError) as e:
                sys.exit(f"kindling.world is not ready ({e}). --standin records a make-believe world instead.")
            causes = planet.causes_from_seed(a.seed, **over) if over else None
            w = create(cfg, a.seed, causes=causes)
            try:
                text = planet.describe(w.causes)
            except Exception as e:
                print(f"no description of the planet ({type(e).__name__}: {e})", file=sys.stderr)
        rec = Recorder(w, cfg, a.out, seed=a.seed, title=title or None, planet_text=text, **fns, **opts)
    print(f"{rec.manifest['title']}: {rec.manifest['planet_text']}")
    drive(rec, steps, a.quiet)
    info(rec.dir, 12)


if __name__ == "__main__":
    main()
