#!/usr/bin/env python
"""Ask what an event hung on: go back, change one thing, rerun with other dice, count.

  python tools/why.py runs/x                    the five top events that can be tested
  python tools/why.py runs/x --event 812        one event
  python tools/why.py runs/x --list 30          only show the ranking, with event numbers and recorded causes
  python tools/why.py runs/x --compare          this ranking beside "largest population change"

Answers are saved in the recording's why.json, where the viewer finds them. The first question compiles for a few minutes.
Do not use it on a recording that is still running: the live server answers those itself.
"""
import argparse
import collections
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))


def by_population(r, events):
    """Score of each event under the rival rule: how far the head count of its place moved from the frame before the event
    to a year after it. An event of the land counts for the nearest settlement within 60 km."""
    from kindling.core.config import RADIUS_KM
    from kindling.core.grid import make_grid
    xyz = make_grid(r.manifest["n_face"]).xyz
    pops = []
    for i in range(len(r)):
        f = r.frame(i)
        pops.append(dict(zip(f.site("uid").astype(int).tolist(), f.site("pop").tolist(), strict=True)))
    out = {}
    for e in events:
        a, b, u = pops[max(e["frame"] - 1, 0)], pops[min(e["frame"] + 4, len(pops) - 1)], e["site_uid"]
        if u < 0 and a and e["cell"] >= 0:
            d, u = max((float(xyz[r.sites[s]["cell"]] @ xyz[e["cell"]]), s) for s in a if s in r.sites)
            u = u if d > math.cos(60 / RADIUS_KM) else -1
        out[e["id"]] = abs(b.get(u, 0) - a.get(u, 0))
    return out


def variety(top):
    n = collections.Counter(e["kind"] for e in top)
    bits = -sum(v / len(top) * math.log2(v / len(top)) for v in n.values())
    places = len({e["site_uid"] if e["site_uid"] >= 0 else -e["cell"] - 2 for e in top})
    return f"{len(n)} kinds, {bits:.2f} bits of variety, {places} places, {len({e['step'] // 520 for e in top})} decades: " + \
        ", ".join(f"{k} {v}" for k, v in n.most_common())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--event", type=int, action="append", help="event number; may be repeated")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--list", type=int, metavar="N")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--trials", type=int, default=16, help="reruns with and as many without the change")
    p.add_argument("--budget", type=float, default=120, help="seconds of rerunning per event")
    p.add_argument("--tries", type=int, default=2, help="how many different changes to test per event")
    p.add_argument("--lead", type=float, default=1., help="years before the event at which a person is taken out")
    p.add_argument("--dry", action="store_true", help="do not write why.json")
    a = p.parse_args()

    from kindling import watcher
    from kindling.history import Recording, store
    r = Recording(a.run)
    events = watcher.rerank(a.run)
    ranked = sorted(events, key=lambda e: (-e["score"], e["id"]))
    if a.list:
        for e in ranked[:a.list]:
            print(f"{e['id']:6} {e['score']:.2f}  {e['title']}. {e['text']}" + (f"  <- {e['causes']}" if e["causes"] else ""))
    if a.compare:
        pop = by_population(r, events)
        rival = sorted(events, key=lambda e: (-pop[e["id"]], e["id"]))
        print("by surprise:          ", variety(ranked[:20]))
        print("by population change: ", variety(rival[:20]))
        print("in both top 20s:      ", len({e["id"] for e in ranked[:20]} & {e["id"] for e in rival[:20]}))
    if a.list or a.compare:
        return
    ids = {e["id"]: e for e in events}
    todo = [ids[i] if i in ids else p.error(f"there is no event {i}") for i in a.event] if a.event else \
        [e for e in ranked if watcher.candidates(e["id"], a.run)][:a.top]
    tty = sys.stdout.isatty()
    for e in todo:
        print(f"\n[{e['id']}] {e['title']}. {e['text']}", flush=True)
        t0 = time.time()

        def progress(share, text):
            print(("\r\033[K" if tty else "  ") + f"{100 * share:3.0f}% {time.time() - t0:4.0f} s  {text}", end="" if tty else "\n", flush=True)
        w = watcher.why(e, a.run, trials=a.trials, budget_s=a.budget, max_tries=a.tries, lead=round(a.lead * 52), progress=progress, save=not a.dry)
        print(("\r\033[K" if tty else "") + "  " + w["text"])
        for t in w.get("tries", []):
            print(f"    {t['change']}: {t['same']} of {t['trials']}, unchanged {t['with_same']} of {t['with_trials']}, p = {t['p']}, {t['verdict']}, {t['seconds']} s")

    # the viewer reads why.json only if the manifest names it, which the recorder does not do by itself
    m = store.read_json(a.run / "manifest.json")
    if not a.dry and not m.get("why"):
        store.write_atomic(a.run / "manifest.json", store.dumps({**m, "why": "why.json"}))


if __name__ == "__main__":
    main()
