"""why(event, run_dir): was it that person, that quake, that machine, or would it have come anyway?

What is compared: the same past up to a chosen week, then many reruns with new dice, half of them with one thing changed.
"It still happened" means an event of the same kind at the same place (see `sameness`) before the same deadline.
"""
import dataclasses
import functools
import time
from pathlib import Path
import jax.numpy as jnp
import numpy as np
from .. import history
from ..core import config as K
from ..core.names import EV, EVENTS
from ..history import store
from ..history.book import Book
from . import links
from .chronicle import Chronicle
from .odds import judge, say, span
from .rerun import _runner, change, ensemble
from .words import _years

YEAR = K.STEPS_PER_YEAR
LEAD = YEAR                # weeks before an event at which its people are taken out of history
_ACTORS = {"leader_rises": "a", "split": "b", "merge": "b", "raid": "a", "conquest": "a", "invention": "b", "first_of_kind": "b"}
_PLACE = {"site_founded", "site_abandoned", "famine", "cold_deaths", "epidemic", "mine_dry", "collapse", "pop_record",
          "trade_opened", "machine_built", "new_material"}
_SKY = {"flood", "drought", "freeze", "meteor", "first_people", "god_act"}
_DOES = ["crushes", "cuts", "lifts water", "warms", "smelts", "hauls", "presses", "spins"]


@dataclasses.dataclass
class Try:
    """One change to test. `split` is the week the reruns part from the recording."""
    kind: str                     # person, spared, hazard, sickness, act, design
    text: str                     # reads after "With ... in 5 of 12 reruns; "
    split: int
    actual: dict                  # Change fields for the unchanged arm (only `spared` needs any)
    changed: dict
    uid: int = -1                 # the person it is about
    cause: int = -1               # event id it takes away
    dice_from: int | None = None  # keep the recorded dice until this week
    undo: bool = False            # leave out the god action logged at `split`


class _Past:
    """A recording's files, with names, opened once per question."""

    def __init__(self, run_dir):
        self.r = history.Recording(run_dir)
        self.dir = self.r.dir
        self.cfg = K.Cfg(**store.read_json(self.dir / "run.json")["cfg"])
        self.book = b = Book(self.r.manifest["seed"], self.cfg)
        b.cast, b.sites, b.designs, b.mats, b.peoples = self.r.cast, self.r.sites, self.r.designs, self.r.manifest["mats"], self.r.peoples
        self.events = {e["id"]: e for e in self.r.events}
        self.step0 = self.r.manifest["step0"]
        self.last = self.step0 + (len(self.r) - 1) * K.STEPS_PER_SEASON
        self.map = Chronicle(cfg=self.cfg)

    def head(self, site_uid, step):
        """Who led a place at the last frame before `step`; -1 if unknown."""
        i = min(max((step - self.step0) // K.STEPS_PER_SEASON, 0), len(self.r) - 1)
        f = self.r.frame(i)
        row = np.nonzero(f.site("uid") == site_uid)[0]
        return int(f.site("head_uid")[row[0]]) if len(row) else -1


def _chain(event, events, deep=4):
    """The recorded causes behind an event, nearest first, itself left out."""
    out, now = [], [event]
    for _ in range(deep):
        now = [events[i] for i in dict.fromkeys(c for e in now for c in e["causes"]) if i in events and events[i] not in out]
        out += now
    return out


def _without(past, uid, step, lead):
    """Take a person out of history `lead` weeks before `step`, or as soon as they lived."""
    c = past.book.cast.get(uid)
    if uid < 0 or c is None or c.get("born_step") is None:
        return None
    at = max(step - lead, past.step0, c["born_step"] + 1)
    if at >= step or (c["died_step"] is not None and c["died_step"] <= at):
        return None
    return Try("person", f"without {c['name']}, gone {_years(step - at)} before,", at, {}, {"kill": uid}, uid=uid)


def _undo(past, x, event):
    """The change that takes away one earlier event, or None when that cannot be done cleanly."""
    b, s, k = past.book, x["step"], x["kind"]
    if s <= past.step0 and k != "god_act":
        return None
    if k == "leader_dies":
        return Try("spared", f"had {b.person(x['a'])} not died that week,", s - 1, {"kill": x["a"]}, {}, uid=x["a"], cause=x["id"])
    if k in ("quake", "eruption") and x["a"] < 0:
        what = dict(calm_step=s - 1, no_vent=1) if k == "eruption" else \
            dict(calm_step=s - 1, calm_cell=x["cell"], calm_km=links.quake_rim(x) * 1.5 + 60)
        return Try("hazard", f"with no {'eruption' if k == 'eruption' else 'earthquake'} that week,", s - 1, {}, what, cause=x["id"], dice_from=s)
    if k == "epidemic":
        return Try("sickness", f"with the sickness kept out of {b.site(x['a'])},", max(s - 13, past.step0), {},
                   dict(heal=x["a"], heal_until=event["step"] + YEAR), cause=x["id"])
    if k == "god_act":
        return Try("act", "without the hand from outside,", s, {}, {}, cause=x["id"], undo=True)
    if k in ("invention", "first_of_kind", "machine_built") and x["design"] in b.designs:
        return Try("design", f"with {b.design(x['design'])} forgotten by everyone,", s, {},
                   {"forget": x["design"] % past.cfg.max_designs}, uid=b.designs[x["design"]]["maker_uid"], cause=x["id"])
    if k in _ACTORS:
        t = _without(past, x[_ACTORS[k]], s, LEAD // 2)
        return t and dataclasses.replace(t, cause=x["id"])
    return None


def _tries(past, event, lead):
    """What could be changed, most telling first: recorded causes, then the person who did it, then whoever led the place."""
    k, out = event["kind"], []
    add = lambda t: out.append(t) if t and all((t.kind, t.uid, t.changed, t.split) != (o.kind, o.uid, o.changed, o.split) for o in out) else None
    for x in _chain(event, past.events):
        # an invention lies behind every machine event; for its own inventor see below
        if x["kind"] == "leader_rises" and k == "leader_dies":
            continue
        add(_undo(past, x, event))
    if k in _ACTORS:
        add(_without(past, event[_ACTORS[k]], event["step"], lead))
    if k == "split":
        add(_without(past, event["a"], event["step"], lead))
    if k in _PLACE and event["site_uid"] >= 0:
        add(_without(past, past.head(event["site_uid"], event["step"] - lead), event["step"], lead))
    if k in _SKY or (k in ("quake", "eruption") and event["a"] < 0):
        out = [t for t in out if t.undo]                             # weather and crust: only what a god did can be undone
    # two tries about one person say nearly the same
    seen, few = set(), []
    for t in out:
        if t.uid < 0 or t.uid not in seen:
            few.append(t)
            seen.add(t.uid)
    return few


def _find(past, event):
    if isinstance(event, dict):
        return event
    if int(event) not in past.events:
        raise ValueError(f"there is no event {event}")
    return past.events[int(event)]


def candidates(event, run_dir, lead=LEAD):
    """[Try] that `why` would consider for an event (dict or id)."""
    past = _Past(run_dir)
    return _tries(past, _find(past, event), lead)


_SIZED = {"famine", "cold_deaths", "epidemic", "split", "merge", "raid", "conquest", "collapse", "site_abandoned", "quake", "leader_rises"}


def sameness(past, event):
    """What counts as "it happened again": the same kind of thing at the same place, and where a kind comes in all sizes, at
    least half as large. Returns (test(rerun event) -> bool, in words)."""
    test, words = _sameness(past, event)
    if event["kind"] not in _SIZED:
        return test, words
    return lambda e: test(e) and e["mag"] >= .5 * event["mag"], words


def _sameness(past, event):
    """Names are left out of it on purpose: without a person, an event that names
    them could never come back, which would prove nothing."""
    b, k, cell, km = past.book, event["kind"], event["cell"], past.map.km
    kinds = {EV[k]}
    place = b.site(event["site_uid"]) if event["site_uid"] >= 0 else "that place"
    here = lambda r: lambda e: km(int(e["cell"]), cell) <= r
    if k in ("invention", "first_of_kind", "machine_built", "machine_burst", "machine_worn_out"):
        d = b.designs.get(event["design"])
        best = -1 if d is None else int((np.asarray(d["effect"]).max(0) / [5, 5, 1, 5, 1, 1, 1, .1]).argmax())
        does = f"a machine that {_DOES[best]}" if best >= 0 else "a machine"
        if k == "invention":
            return lambda e: e["kind"] in kinds and (best < 0 or e["does"] == best), f"the invention of {does}"
        if k == "first_of_kind":
            return lambda e: e["kind"] in kinds and (best < 0 or e["does"] == best), f"the first of a new kind of machine, {does[2:]},"
        did = dict(machine_built="going to work", machine_burst="bursting", machine_worn_out="wearing out")[k]
        return lambda e: e["kind"] in kinds and (best < 0 or e["does"] == best) and here(1)(e), f"{does} {did} at {place}"
    if k == "new_material":
        m = next((m for m in reversed(b.mats) if m["slot"] == event["a"]), None)
        if m is None:
            return lambda e: e["kind"] in kinds, "a new material"
        from ..materials.slots import distance
        want = jnp.asarray(m["props"], jnp.float32)
        return lambda e: e["kind"] in kinds and float(distance(jnp.asarray(e["props"]), want)) < .15, f"the making of {m['name']}, or of something hard to tell from it,"
    if k == "knowhow_lost":
        slot = event["design"] % past.cfg.max_designs
        return lambda e: e["kind"] in kinds and e["a"] == slot, f"the loss of {b.design(event['design'])}"
    if k == "leader_dies":
        return lambda e: e["kind"] in kinds and e["a"] == event["a"], f"the death of {b.person(event['a'])}"
    if k == "trade_opened":
        ends = {event["a"], event["b"]}
        return lambda e: e["kind"] in kinds and {int(e["a"]), int(e["b"])} == ends, f"trade between {b.site(event['a'])} and {b.site(event['b'])}"
    if k == "pop_record":
        return lambda e: e["kind"] in kinds and e["mag"] >= event["mag"] - .01, "a settlement of that size"
    if k == "quake" and event["a"] >= 0:
        return lambda e: e["kind"] in kinds and e["a"] == event["a"], f"earthquake damage at {place}"
    if k == "site_founded":
        return lambda e: e["kind"] in kinds and here(15)(e), f"a settlement within 15 km of {place}"
    if k in ("split", "merge", "raid", "conquest"):
        noun = dict(split="a split", merge="a merger of peoples", raid="a raid", conquest="a conquest")[k]
        at = max((v["founded_step"], v["name"]) for v in [*b.sites.values(), {"founded_step": -1, "name": "that place"}] if v.get("cell", cell) == cell)[1]
        return lambda e: e["kind"] in kinds and here(15)(e), f"{noun} at or near {at}"
    if k == "fire":
        return lambda e: e["kind"] in kinds and here(30)(e), "a wildfire within 30 km of the same place"
    noun = dict(famine="a famine at", cold_deaths="deaths from cold at", epidemic="sickness at", site_abandoned="the end of",
                mine_dry="an ore running out at", collapse="the fall of rule from", leader_rises="a leader rising at").get(k, f"{k.replace('_', ' ')} at")
    return lambda e: e["kind"] in kinds and here(1)(e), f"{noun} {place}"


def _worlds(past, t, step_fn):
    w = history.replay(past.dir, t.split, step_fn)
    return w, history.replay(past.dir, t.split, step_fn, actions_at_step=False) if t.undo else w


def _text(event, name):
    k = event["kind"]
    if k in ("quake", "eruption"):
        return "The crust did this by itself: strain builds where plates grind past each other until it gives. Nothing people do reaches it, so nothing was rerun."
    if k in _SKY - {"first_people", "god_act"}:
        return "This came from the planet's own weather, which does not depend on anything people do, so nothing was rerun."
    if k == "god_act":
        return "This was done from outside. Ask about what came after it."
    if k == "first_people":
        return "This is where the story begins; there is no earlier world to rerun."
    return "No earlier event or person is recorded that could be taken away to test this, so nothing was rerun."


def why(event, run_dir, *, trials=12, budget_s=75., max_tries=2, lead=LEAD, slack=None, progress=None, save=True, only=None,
        systems=None, step_fn=None):
    """Counterfactual answer for one event (dict or id) of a recording.

    trials     reruns per arm; budget_s seconds of rerunning over all changes tried (compiling comes on top, once)
    max_tries  how many different changes to test; the threshold for a claim is tightened accordingly
    progress   called with (share done 0..1, text)
    only       a list of Try to test instead of the usual ones
    systems, step_fn   for recordings of another world than kindling.world: its systems (see rerun) and its w -> w
    Returns, and saves in why.json, {text, chain, trials, same, without_uid} plus what a reader needs to check it:
    with_trials, with_same (reruns with nothing changed), flips (pairs with the same dice that ended differently), change, p,
    verdict (see odds.judge), split_step (where the reruns part from the recording), from_step and until_step (when it had to
    happen to count), outcome, seconds, tries (all changes tested).
    """
    t0 = time.monotonic()
    past = _Past(run_dir)
    event = _find(past, event)
    tell = progress or (lambda share, text: None)
    chain = [x["id"] for x in _chain(event, past.events)]
    base = {"text": "", "chain": [*sorted(chain), event["id"]], "trials": 0, "same": 0, "without_uid": -1}
    tries = only if only is not None else _tries(past, event, lead)[:max_tries]
    if not tries:
        return _save(past, event, {**base, "text": _text(event, past.book)}, save)
    like, outcome = sameness(past, event)
    done, log = [], store.read_json(past.dir / "actions.json", [])
    apply_fn = history.recorder.default_apply(past.cfg) if log else None
    for i, t in enumerate(tries):
        gap = event["step"] - t.split
        until = event["step"] + (min(max(gap // 2, K.STEPS_PER_SEASON), YEAR) if slack is None else slack)
        # Taking someone away is itself a shock: their place may split or fall for that alone. What happens in the first
        # half of the run-up is therefore not counted, in either arm.
        after = t.split + gap // 2 if t.kind == "person" else t.split
        happened = functools.partial(lambda after, e: int(e["step"]) > after and like(e), after)
        first = "" if _runner.cache_info().currsize else "; the first question of a session also has to compile, which can take minutes"
        tell(i / len(tries), f"going back to year {t.split // YEAR + 1}{first}")
        a, b = _worlds(past, t, step_fn)
        if t.changed.get("kill", -1) >= 0 and not bool((a.ppl.alive & (a.ppl.uid == t.changed["kill"])).any()):
            continue
        arms = [(a, change(**t.actual)), (b, change(**t.changed))]
        left = max(budget_s - sum(d["seconds"] for d in done), 0) / (len(tries) - i)
        said = functools.partial(lambda i, n, m, c: tell((i + n / m) / len(tries), f"{outcome}: {c[0]} of {n} reruns as it was, {c[1]} of {n} {t.text.rstrip(',')}"), i)
        (r1, r0), sec = ensemble(arms, past.cfg, until, happened, trials=trials, budget_s=left, progress=said, actions=log,
                                    apply_fn=apply_fn, dice_from=t.dice_from, systems=systems)
        n, k1, k0 = len(r0), sum(r1), sum(r0)
        done.append({"change": t.text.rstrip(","), "kind": t.kind, "cause": t.cause, "without_uid": t.uid, "trials": n, "same": k0,
                     "with_trials": n, "with_same": k1, "flips": sum(x != y for x, y in zip(r1, r0, strict=True)),
                     "split_step": t.split, "from_step": after, "until_step": until, "seconds": round(sec, 1), "_text": t.text})
    if not done:
        return _save(past, event, {**base, "text": _text(event, past.book)}, save)
    for d in done:
        d.update(judge(d["with_same"], d["with_trials"], d["same"], d["trials"], len(done), d["flips"]))
        d["with_range"], d["without_range"] = ([round(x, 2) for x in span(d[a], d[b])] for a, b in (("with_same", "with_trials"), ("same", "trials")))
        late = _years(d["until_step"] - event["step"])
        size = "at least half as large and " if event["kind"] in _SIZED else ""
        d["text"] = say(d["verdict"], f"{outcome}, {size}no later than {late} after the real one,", d.pop("_text").rstrip(","),
                        d["with_same"], d["with_trials"], d["same"], d["trials"], d["p"])
    best = min(done, key=lambda d: (d["verdict"] not in ("needed", "held_back"), d["p"], done.index(d)))
    text = best["text"]
    if len(done) > 1:
        rest = [d for d in done if d is not best]
        text += " Also tried: " + "; ".join(f"{d['change']}, it happened in {d['same']} of {d['trials']}" for d in rest) + "."
    text = text[0].upper() + text[1:]
    keep = {k: v for k, v in best.items() if k not in ("text", "kind")}
    ans = {**base, **keep, "text": text, "outcome": outcome, "seconds": round(time.monotonic() - t0, 1), "tries": done}
    tell(1., text)
    return _save(past, event, ans, save)


def _save(past, event, ans, save):
    if save:
        path = Path(past.dir) / "why.json"
        old = store.read_json(path, {}) or {}
        old[str(event["id"])] = ans
        store.write_atomic(path, store.dumps(old))
    return ans


assert set(_ACTORS) | _PLACE | _SKY <= set(EVENTS)
