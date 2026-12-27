"""Tell a finished recording again with today's words, without simulating anything.

    python -m kindling.watcher.again runs/x [--out runs/x-again]      (--out: a copy that shares the big files)

The events of the recording, and the small ones it had folded away, are put through the same `Book` calls the recorder
makes, frame by frame. God actions and people stay as they are. Machines are named anew, and so are a place that had the name
of one still lived in and a people that had the name of an earlier one.
"""
import os
import shutil
from pathlib import Path
import numpy as np
from ..core import config as K
from ..core.names import EVENTS
from ..history import Recording, store
from ..history.book import Book


def _raw(r):
    """[(step, kind index, cell, a, b, mag, by god, old id or -1)] as the simulation gave them, in the order they were told."""
    small = iter(store.read_json(r.dir / "notices.json", []) or [])
    n, out = next(small, None), []
    for e in [*sorted(r.events, key=lambda e: e["id"]), None]:
        while n is not None and (e is None or n[0] <= e["id"]):
            out.append((*n[1:7], bool(n[7]), -1))
            n = next(small, None)
        if e is not None and "story" not in e:
            out.append((e["step"], EVENTS.index(e["kind"]), e["cell"], e["a"], e["b"], e["mag"], bool(e.get("act")), e["id"]))
    return out


def retell(run_dir, stories=True):
    """A `Book` with everything told anew. book.old_ids: {new event id: id in the recording}."""
    from . import Teller, describe_event
    r = Recording(run_dir)
    m = r.manifest
    cfg = K.Cfg(**store.read_json(r.dir / "run.json")["cfg"])
    b = Book(m["seed"], cfg, describe=describe_event, teller=Teller() if stories else None)
    b.answered = {int(k) for k, v in (r.why or {}).items() if v.get("verdict") not in (None, "luck", "unclear")}
    b.old_ids, was = {}, {e["id"]: e for e in r.events}
    b.mats, said = [], {}
    everyone, sites, designs = r.cast, r.sites, r.designs
    rows, at, step0 = _raw(r), 0, m["step0"]
    met = sorted(everyone.items(), key=lambda z: z[1]["seen_step"])
    made = sorted(designs.values(), key=lambda d: (d["step"], d["id"]))
    first = sorted(sites.items(), key=lambda z: z[1]["founded_step"])
    i = j = k = 0

    def meet(u):
        if u in everyone and u not in b.cast:
            b.cast[u] = {**everyone[u], "died_step": None, "text": ""}
            b.cast[u].pop("people", None)

    for f in range(len(r)):
        x, step = r.frame(f), r.step(f)
        while i < len(met) and met[i][1]["seen_step"] <= step:
            meet(met[i][0])
            i += 1
        while j < len(made) and made[j]["step"] <= step:
            d = made[j] = dict(made[j])
            meet(d["maker_uid"])                               # shown in no frame yet, perhaps
            if "effect" in d:                                  # a machine is called by the work it saves most, as today
                d["name"], d["what"] = b.call_it(d["maker_uid"], d["source"], d["effect"], d["temp"])
            b.designs[d["id"]] = d
            b._touch("designs", made[j]["id"])
            j += 1
        while k < len(first) and first[k][1]["founded_step"] <= step:
            u, s = first[k]
            twin = any(x["name"] == s["name"] and x["ended_step"] is None for x in b.sites.values())
            b.sites[u] = {**s, "ended_step": None, **({"name": b.site_name(u, s["folk"])} if twin else {})}
            k += 1
        for s in b.sites:
            end = sites[s]["ended_step"]
            if end is not None and end <= step:
                b.sites[s]["ended_step"] = end
        for u in b.cast:
            died = everyone[u]["died_step"]
            if died is not None and died <= step:
                b.cast[u]["died_step"] = died
        for q in m["mats"]:
            if q["alive_from_frame"] == f:
                b.mats.append({"made": b.made_from(q["src"]), **q})
        todo = []
        while at < len(rows) and (rows[at][0] < step or (rows[at][0] == step and not rows[at][6]) or f == len(r) - 1):
            todo.append(rows[at])
            at += 1
        for q in todo:
            e = b._event(q[0], *q[1:6], q[6])
            e["_old"] = q[7]
            if q[7] in was and q[6] and was[q[7]]["kind"] == "god_act":
                e.update({n: was[q[7]][n] for n in ("uid", "design")}, _said=said.get(q[0]))
            b.waiting.append(e)
        _close(b, f, step, step0, x)
    for u in b.cast:
        b.cast[u]["text"] = b.life(u)
        if "people" in everyone[u]:
            b.cast[u].setdefault("people", everyone[u]["people"])
    return b


def _close(b, f, step, step0, x):
    """The part of `Book.frame` that tells events, from recorded rows."""
    n = x.sites
    b.present, b._spots = {int(u) for u in x.site("uid")}, None
    for p, c in zip(x.person("uid"), x.person("site_uid")):
        if int(p) in b.cast:
            b.cast[int(p)]["site_uid"] = int(c)
    b.track({int(p): int(c) for p, c in zip(x.person("uid"), x.person("site_uid"))})
    b._count(n)
    b.pop = {int(u): int(p) for u, p in n[:, [0, 2]].tolist()}
    b._allegiance(n, step)               # season by season as it was seen: the tables of the last frame have forgotten who was gone for a while
    ranks = {int(u): int(k) for u, k in zip(x.person("uid"), x.person("rank"))}
    b.ranks, b._ranks = {**ranks, **b._ranks}, ranks
    k = len(b.events)
    b._publish_events(f, step0)
    for e in b.events[k:]:
        old = e.pop("_old", -1)
        if old >= 0:
            b.old_ids[e["id"]] = old
    if b.teller:
        b._stories(f, step, _wide(b, n), step0)


def _wide(b, rows):
    """Rows of an older recording lack the later columns: -1, not known."""
    from ..history.observe import SITE_FIELDS
    gap = len(SITE_FIELDS) - rows.shape[1]
    return np.concatenate([rows, np.full((len(rows), gap), -1., rows.dtype)], 1) if gap > 0 else rows


def write(book, run_dir, out=None):
    """Put a retold book into a recording: over its old words, or into a copy whose big files are links."""
    run_dir = Path(run_dir)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True)
        for p in run_dir.iterdir():
            if p.is_file():
                (shutil.copy2 if p.suffix == ".json" else os.link)(p, out / p.name)
        (out / "ckpt").mkdir()
        for p in (run_dir / "ckpt").glob("*"):
            os.link(p, out / "ckpt" / p.name)
        run_dir = out
    new = {v: k for k, v in book.old_ids.items()}
    why = store.read_json(run_dir / "why.json", {}) or {}
    ids = lambda xs: [new[i] for i in xs if i in new]
    why = {str(new[int(k)]): {**v, "chain": ids(v.get("chain", [])), **({"cause": new.get(v["cause"], -1)} if "cause" in v else {})} for k, v in why.items() if int(k) in new}
    store.write_atomic(run_dir / "why.json", store.dumps(why))
    for k, v in why.items():                                   # an event whose cause was found is news, however small it looked
        e = book.events[int(k)]
        if v.get("verdict") not in (None, "luck", "unclear") and v.get("headline"):
            e["score"] = max(e["score"], .75 if "would have had" in v["headline"] else .6)
            e["text"] += " " + v["headline"]
    for what, told in ("sites", book.sites), ("peoples", book.peoples):       # only the names: all else was right
        was = store.read_json(run_dir / f"{what}.json", {}) or {}
        new = {k: {**v, "name": told[int(k)]["name"]} if int(k) in told else v for k, v in was.items()}
        if new != was:
            store.write_atomic(run_dir / f"{what}.json", store.dumps(new))
    m = store.read_json(run_dir / "manifest.json")
    m["mats"] = book.mats
    book.changed = {"events", "notices", "cast", "designs"}
    book.touched["cast"], book.touched["designs"] = set(book.cast), set(book.designs)
    book.write(run_dir)
    store.write_atomic(run_dir / "manifest.json", store.dumps(m))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--top", type=int, default=30, help="print this many of the best")
    p.add_argument("--dry", action="store_true", help="write nothing")
    a = p.parse_args()
    b = retell(a.run)
    if not a.dry:
        write(b, a.run, a.out)
    print(f"{len(b.events)} entries, {len(b.notices)} small events folded into them")
    for e in sorted(b.events, key=lambda e: -e["score"])[:a.top]:
        print(f"{e['score']:.2f}  {e['title']} | {e['text']}")
