"""why(event, run_dir): was it that person, that quake, that machine, or would it have come anyway? And what grew out of it?

History is taken up a little before the event and run on for many years, over and over. Half of the reruns lose the person
the question is about. The other half lose somebody else of the same age from the same place, a different one each time:
any death nudges a world onto another path, and only what goes beyond that nudge may be credited to a person.

Up to the week of the event the dice fall as they did in the recording, so the question is about this event and not about
events of its sort; from then on every pair of reruns has dice of its own, so that one lucky future proves nothing. The
person is lost in a different week in each pair, for the same reason. So how often an event came again says how firmly it
hung on somebody given the luck of those months, not how often it would come in a history with other luck before it.

With the same dice before the event, losing one person ends much the same way each time. Sixteen reruns without somebody are
therefore not sixteen witnesses: where losing half of the bystanders would also have undone the event, half of them look
like its cause. So a person is named only if hardly any other loss did the same (`odds.bystander`).

Some reruns lose nobody but have other luck from the start. They show how much luck it took besides.

One more rerun has nothing changed at all. If the event does not come back even there, `sameness` fails to recognise it
or the recording is from other code, and nothing is claimed about it.

Three things are compared: did it happen again (see `sameness`), how many people lived there years later, and for machines,
whether that place ever had one that does the same. The first is known soon after the event, so all reruns go that far;
the others take many years, so a few reruns are carried on, and more of them only while the answer is open.
"""
import dataclasses
import time
from pathlib import Path
import jax.numpy as jnp
import numpy as np
from .. import history
from ..core import config as K
from ..core.names import EV, EVENTS
from ..history import store
from ..history.book import Book
from . import answer, links, rerun, words
from .chronicle import Chronicle
from .odds import SURE, bystander, fisher, holm, judge, ranks, span
from .rerun import change

YEAR = K.STEPS_PER_YEAR
LEAD = YEAR // 2           # weeks before an event at which its people are taken out of history, at the earliest
FAR = 5 * YEAR             # a recorded cause older than this is not asked about: too much happens in between
LOOKS = (6, 10)            # reruns per side taken the whole way after which an answer may already be clear
AROUND_KM = 100.
FRESH = 8                  # reruns with nobody lost and other luck all the way
_ACTORS = {"leader_rises": "a", "split": "b", "merge": "b", "raid": "a", "conquest": "a", "invention": "b", "first_of_kind": "b"}
_PLACE = {"site_founded", "site_abandoned", "famine", "cold_deaths", "epidemic", "mine_dry", "collapse", "pop_record",
          "trade_opened", "machine_built", "new_material"}
_SKY = {"flood", "drought", "freeze", "meteor", "first_people", "god_act"}
_MACHINE = {"invention", "first_of_kind", "machine_built"}
_SLOW = _MACHINE | {"site_founded", "new_material"}          # may come up to a year late and still be the same thing
_DOES = ["grinds or crushes", "cuts", "lifts water", "gives warmth", "smelts", "hauls loads", "presses", "spins thread"]


@dataclasses.dataclass
class Try:
    """One change to test."""
    kind: str                     # person, spared, hazard, sickness, act, design
    text: str                     # starts a sentence: "Without Tamsin"
    split: int                    # the week the reruns part from the recording
    changed: dict                 # Change fields of the reruns with the change; a person's death week is filled in later
    uid: int = -1                 # the person it is about
    cause: int = -1               # event id it takes away
    dice_from: int = -1           # keep the recorded dice until this week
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

    def pathfinder(self, event, step_fn=None):
        """Who led the band that made a settlement, or that left one for good: the one whose fame rose with the founding.
        Needs the exact worlds around it. None if nobody stands out."""
        a, b = (history.replay(self.dir, event["step"] - i, step_fn) for i in (1, 0))
        w = b if event["kind"] == "site_founded" else a                      # where they lived after, or before
        p, q = a.ppl, b.ppl
        rose = np.where(np.asarray(p.uid == q.uid) & np.asarray(q.alive), np.asarray(q.fame) - np.asarray(p.fame), 0.)
        rose = np.where(np.asarray(w.sites.uid)[np.clip(np.asarray(w.ppl.site), 0, None)] == event["site_uid"], rose, 0.)
        return int(q.uid[int(rose.argmax())]) if rose.max() > .4 else None

    def place(self, event):
        """(name, cell, km around it that count as it) of where an event happened."""
        x = self.r.sites.get(event["site_uid"])
        cell = x["cell"] if x else event["cell"]
        if not x:                                                # the settlement that stood there
            step = event["step"]
            old = [(v["founded_step"], u) for u, v in self.r.sites.items() if v["cell"] == cell and v["founded_step"] <= step]
            x = self.r.sites[max(old)[1]] if old else None
        return x["name"] if x else "that place", cell, 15. if event["kind"] == "site_founded" else 1.


def _chain(event, events, deep=4):
    """The recorded causes behind an event, nearest first, itself left out."""
    out, now = [], [event]
    for _ in range(deep):
        now = [events[i] for i in dict.fromkeys(c for e in now for c in e["causes"]) if i in events and events[i] not in out]
        out += now
    return out


def _without(past, uid, step, lead):
    """Take a person out of history up to `lead` weeks before `step`."""
    c = past.book.cast.get(uid)
    if uid < 0 or c is None or c.get("born_step") is None:
        return None
    at = max(step - lead, past.step0, c["born_step"] + 1)
    if at >= step or (c["died_step"] is not None and c["died_step"] <= at):
        return None
    return Try("person", f"Without {c['name']}", at, {"kill": uid}, uid=uid, dice_from=step)


def _undo(past, x, event):
    """The change that takes away one earlier event, or None when that cannot be done cleanly."""
    b, s, k = past.book, x["step"], x["kind"]
    if s <= past.step0 and k != "god_act":
        return None
    if k == "leader_dies":
        return Try("spared", f"Had {b.person(x['a'])} not died that week", s - 1, {}, uid=x["a"], cause=x["id"])
    if k in ("quake", "eruption") and x["a"] < 0:
        what = dict(calm_step=s - 1, no_vent=1) if k == "eruption" else \
            dict(calm_step=s - 1, calm_cell=x["cell"], calm_km=links.quake_rim(x) * 1.5 + 60)
        return Try("hazard", f"Without the {'eruption' if k == 'eruption' else 'earthquake'}", s - 1, what, cause=x["id"], dice_from=s)
    if k == "epidemic":
        return Try("sickness", f"Had the sickness been kept out of {b.site(x['a'])}", max(s - 13, past.step0),
                   dict(heal=x["a"], heal_until=event["step"] + YEAR), cause=x["id"])
    if k == "god_act":
        return Try("act", "Without the hand from outside", s, {}, cause=x["id"], undo=True)
    if k in _MACHINE and x["design"] in b.designs:
        return Try("design", f"Had everyone forgotten {b.design(x['design'])}", s, {"forget": x["design"] % past.cfg.max_designs}, cause=x["id"])
    if k in _ACTORS:
        t = _without(past, x[_ACTORS[k]], s, LEAD)
        return t and dataclasses.replace(t, cause=x["id"])
    return None


def _tries(past, event, lead, pathfinder=None):
    """What could be changed, most telling first: who did it, the recorded causes, then whoever led the place."""
    k, out = event["kind"], []
    add = lambda t: out.append(t) if t and all((t.kind, t.uid, t.changed, t.split) != (o.kind, o.uid, o.changed, o.split) for o in out) else None
    if k in _ACTORS:
        add(_without(past, event[_ACTORS[k]], event["step"], lead))
    if k == "site_founded":
        add(_without(past, past.head(event["site_uid"], event["step"] + 13) if pathfinder is None else pathfinder, event["step"], lead))
    if k == "site_abandoned" and pathfinder is not None:
        add(_without(past, pathfinder, event["step"], lead))
    if k == "leader_dies":
        add(_undo(past, event, event))
    if k == "machine_built" and event["design"] in past.book.designs:         # whose machine it is, if they were still about
        add(_without(past, past.book.designs[event["design"]]["maker_uid"], event["step"], lead))
    for x in _chain(event, past.events):
        if event["step"] - x["step"] <= FAR and not (x["kind"] == "leader_rises" and k == "leader_dies"):
            add(_undo(past, x, event))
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


def questions(run_dir, years=20, lead=LEAD):
    """[(worth, event, Try)], most promising first: events after which a place went another way than the planet did, where
    one person was a large part of the people there. One question per person. Read off the recording alone; only reruns can
    tell if it is so."""
    past = _Past(run_dir)
    n, per = len(past.r), K.STEPS_PER_SEASON
    pops, total = [], []
    for i in range(n):
        f = past.r.frame(i)
        pops.append(dict(zip(f.site("cell").astype(int).tolist(), f.site("pop").tolist(), strict=True)))
        total.append(max(sum(pops[-1].values()), 1.))
    out = []
    for e in past.events.values():
        if e.get("story"):                                           # sums up years; there is no week to go back to
            continue
        i = min(max((e["step"] - past.step0) // per, 0), n - 1)
        j = min(i + years * YEAR // per, n - 1)
        if j - i < 8:                                                # what came of it is not in the recording
            continue
        t = next(iter(_tries(past, e, lead)), None)
        if t is None or t.uid < 0:
            continue
        cell = past.place(e)[1]
        was, became = pops[i].get(cell, 0.), pops[j].get(cell, 0.)
        base = max(was, pops[min(i + 1, n - 1)].get(cell, 0.)) if e["kind"] == "site_founded" else was
        if base < 1:
            continue
        swing = abs(became - was * total[j] / total[i])
        swing /= swing + 20
        out.append((round(swing * min(12 / base, 1.) ** .5 * (.5 + e["score"]), 4), e, t))
    out.sort(key=lambda x: (-x[0], x[1]["id"]))
    who = set()
    return [x for x in out if x[2].uid not in who and not who.add(x[2].uid)]


_SIZED = {"famine", "cold_deaths", "epidemic", "split", "merge", "raid", "conquest", "collapse", "site_abandoned", "quake", "leader_rises"}


def sameness(past, event):
    """What counts as "it happened again": the same kind of thing at the same place, and where a kind comes in all sizes, at
    least half as large. Returns (test(rerun event) -> bool, a name for it, a clause for its not happening)."""
    test, name, never = _sameness(past, event)
    if event["kind"] not in _SIZED:
        return test, name, never
    return lambda e: test(e) and e["mag"] >= .5 * event["mag"], name, never


def _best(past, event):
    """What the machine of an event is best at, as an effect number; -1 if it is not about one."""
    d = past.book.designs.get(event["design"])
    return -1 if d is None else words.best(d)[0]


def _sameness(past, event):
    """People are left out of it on purpose: without a person, an event that names them could never come back, which would
    prove nothing."""
    b, k, cell, km = past.book, event["kind"], event["cell"], past.map.km
    kinds = {EV[k]}
    if k in ("raid", "conquest"):                                    # they happen at the raided place, not where the leader lives
        event = {**event, "site_uid": -1}
    place = b.site(event["site_uid"]) if event["site_uid"] >= 0 else past.place(event)[0]
    here = lambda r: lambda e: km(int(e["cell"]), cell) <= r
    if k in ("invention", "first_of_kind", "machine_built", "machine_burst", "machine_worn_out"):
        best = _best(past, event)
        thing = f"machine that {_DOES[best]}" if best >= 0 else "machine"
        does = lambda e: best < 0 or bool(e["does"] >> best & 1)
        if k in ("invention", "first_of_kind"):
            # any inventor will do, and whether the library calls it a new kind depends on what else is in it
            both = {EV["invention"], EV["first_of_kind"]}
            return lambda e: e["kind"] in both and does(e) and here(15)(e), f"the invention of a {thing} at {place}", \
                f"nobody at {place} thought of a {thing}"
        did, no = dict(machine_built=("going to work", "went to work"), machine_burst=("bursting", "burst"),
                       machine_worn_out=("wearing out", "wore out"))[k]
        return lambda e: e["kind"] in kinds and does(e) and here(1)(e), f"a {thing} {did} at {place}", f"no {thing} {no} at {place}"
    if k == "new_material":
        m = next((m for m in reversed(b.mats) if m["slot"] == event["a"]), None)
        if m is None:
            return lambda e: e["kind"] in kinds, "a new material", "no new material was made"
        from ..materials.slots import distance
        want = jnp.asarray(m["props"], jnp.float32)
        return lambda e: e["kind"] in kinds and float(distance(jnp.asarray(e["props"]), want)) < .15, \
            f"the making of {m['name']}, or of something hard to tell from it", f"nobody made anything like {m['name']}"
    if k == "knowhow_lost":
        slot = event["design"] % past.cfg.max_designs
        return lambda e: e["kind"] in kinds and e["a"] == slot, f"the loss of {b.design(event['design'])}", f"{b.design(event['design'])} was not forgotten"
    if k == "leader_dies":
        return lambda e: e["kind"] in kinds and e["a"] == event["a"], f"the death of {b.person(event['a'])}", f"{b.person(event['a'])} lived on"
    if k == "trade_opened":
        ends, two = {event["a"], event["b"]}, f"{b.site(event['a'])} and {b.site(event['b'])}"
        return lambda e: e["kind"] in kinds and {int(e["a"]), int(e["b"])} == ends, f"trade between {two}", f"{two} did not trade"
    if k == "pop_record":
        return lambda e: e["kind"] in kinds and e["mag"] >= event["mag"] - .01, "a settlement of that size", "no place grew that large"
    if k == "quake" and event["a"] >= 0:
        return lambda e: e["kind"] in kinds and e["a"] == event["a"], f"earthquake damage at {place}", f"the earthquake spared {place}"
    if k == "site_founded":
        return lambda e: e["kind"] in kinds and here(15)(e), f"a settlement at {place} or within 15 km of it", "nobody settled there"
    if k in ("split", "merge", "raid", "conquest"):
        noun = dict(split="split", merge="merger of peoples", raid="raid", conquest="takeover")[k]
        return lambda e: e["kind"] in kinds and here(15)(e), f"a {noun} at or near {place}", f"there was no {noun} at or near {place}"
    if k == "fire":
        return lambda e: e["kind"] in kinds and here(30)(e), "a wildfire within 30 km of the same place", "there was no such fire"
    noun, never = dict(
        famine=("a famine at", "there was no famine at"), cold_deaths=("deaths from cold at", "nobody froze at"),
        epidemic=("sickness at", "no sickness came to"), site_abandoned=("the end of", "people did not give up"),
        mine_dry=("an ore running out at", "no ore ran out at"), collapse=("the fall of rule from", "rule held at"),
        leader_rises=("a leader rising at", "no new leader rose at")).get(k, (f"{k.replace('_', ' ')} at", f"there was no {k.replace('_', ' ')} at"))
    return lambda e: e["kind"] in kinds and here(1)(e), f"{noun} {place}", f"{never} {place}"


# --- the reruns ---------------------------------------------------------------------------------------------------------

def peers(w, uid, n, seed):
    """(n people to lose instead of `uid`, where they are from in words): grown, from the same place, the closest in age
    first in line. A place with too few lends from the same people, then from anyone."""
    p = w.ppl
    alive, ids, site, born, root = (np.asarray(x) for x in (p.alive, p.uid, p.site, p.born, p.root))
    row = np.nonzero(alive & (ids == uid))[0]
    if not len(row):
        return [], ""
    r = row[0]
    ok = alive & (ids != uid) & (int(w.step) - born >= 15 * YEAR)
    near, whence = np.nonzero(ok & (site == site[r]))[0], "from the same place"
    if len(near) < 4:
        near, whence = np.nonzero(ok & ((site == site[r]) | (root == root[r])))[0], "of the same people"
    if len(near) < 4:
        near, whence = np.nonzero(ok)[0], "from anywhere"
    pool = near[np.argsort(np.abs(born[near] - born[r]), kind="stable")][:max(n, 4)]
    return ids[np.random.default_rng([abs(int(uid)), int(seed)]).permutation(pool)].tolist(), whence


def _pair(event, t, worlds, others, salt, log):
    """Two reruns with the same dice: with the change, and with something as large that should not matter."""
    w, bare = worlds
    a, b, new = dict(t.changed), {}, t.dice_from if t.dice_from >= 0 else None
    if t.kind == "person":
        # another week each time, from the start of the run-up to three quarters of the way through it
        shift = np.random.default_rng([int(event["id"]), salt]).random()
        week = t.split + int((salt * 5 % 16 + shift) / 16 * .75 * (event["step"] - t.split))
        a["kill_step"], b["kill_step"] = week, week
    other = others[(salt - 1) % len(others)] if others else -1
    if t.kind == "spared":                       # somebody dies that week in either case
        a, b = {"kill": other}, {"kill": t.uid}
    elif t.kind == "person":
        b["kill"] = other
    return rerun.lane(bare if t.undo else w, change(**a), salt, new, log), rerun.lane(w, change(**b), salt, new, log)


class _Tally:
    """What came of each rerun of one Try, side by side: [without the thing, with it]."""

    def __init__(self, past, event, t, slack):
        self.like, self.outcome, self.never = sameness(past, event)
        self.after = event["step"] - max((event["step"] - t.split) // 4, 1) if t.kind == "person" else t.split
        self.until, self.event = event["step"] + slack, event
        self.name, cell, near = past.place(event)
        km = lambda r: np.array([past.map.km(c, cell) <= r for c in range(past.cfg.n_cells)]) if cell >= 0 else np.zeros(past.cfg.n_cells, bool)
        self.here, self.round = km(near), km(AROUND_KM)
        self.best = _best(past, event) if event["kind"] in _MACHINE else -1
        self.asks_again = not (event["kind"] == "leader_dies" and t.uid == event["a"])
        self.again, self.early, self.people, self.machine = ([[], []] for _ in range(4))
        self.new_only = event["step"] - slack if event["kind"] == "site_founded" else None        # not its older neighbours

    def near(self, pairs):
        """How often it happened again. All pairs have passed the last week that counts."""
        self.again = [[self.came(p[side]) for p in pairs] for side in (0, 1)]
        # taking a leader out may bring the very thing on at once: it did not fail to happen then, it came sooner
        self.early = [[any(max(int(p[side].ch.kill_step), 0) < int(e["step"]) <= self.after and self.like(e) for e in p[side].seen)
                       for p in pairs] for side in (0, 1)]

    def came(self, x):
        return any(self.after < int(e["step"]) <= self.until and self.like(e) for e in x.seen)

    def far(self, pairs, at):
        """What the place was like at week `at`, for pairs that have come that far."""
        def lived(where, mask, new=None):
            on = (where["cell"] >= 0) & mask[np.clip(where["cell"], 0, None)] & (True if new is None else where["founded"] >= new)
            return int(where["pop"][on].sum())

        def has(where):
            return bool((((where["does"] >> max(self.best, 0)) & 1) * ((where["cell"] >= 0) & self.here[np.clip(where["cell"], 0, None)])).any())
        last = lambda x: x.where[x.steps.index(at)]
        both = lambda f: [[f(p[side]) for p in pairs] for side in (0, 1)]
        self.people = both(lambda x: lived(last(x), self.here, self.new_only))
        self.around = both(lambda x: lived(last(x), self.round))
        self.machine = both(lambda x: any(has(w) for s, w in zip(x.steps, x.where, strict=True) if self.event["step"] <= s <= at))

    def like_others(self, pairs, what):
        """Chance that a random neighbour of the person would look as much like the cause, by what became of those lost instead."""
        here, there = dict(again=self.again, people=self.people, machine=self.machine)[what]
        mid, odd = float(np.median(here)), {}
        side = np.sign(np.median(there) - mid) or np.sign(np.mean(there) - np.mean(here))
        for p, x in zip(pairs, there, strict=False):                     # `far` covers fewer pairs than there are
            odd.setdefault(int(p[1].ch.kill), []).append((x - mid) * side <= 0)
        return bystander(int(np.ceil(sum(np.mean(v) for v in odd.values()) - 1e-9)), len(odd))

    def tests(self):
        """{what: raw chance that luck alone sets the two sides this far apart}"""
        n, m = len(self.again[0]), len(self.people[0])
        out = {"people": ranks(*self.people)}
        if self.asks_again:
            out["again"] = fisher(sum(self.again[0]), n, sum(self.again[1]), n)
        if self.best >= 0:
            out["machine"] = fisher(sum(self.machine[0]), m, sum(self.machine[1]), m)
        return out


def _ask(past, event, t, *, dice, trials, budget_s, years, slack, n_tries, log, step_fn, systems, tell):
    w = history.replay(past.dir, t.split, step_fn)
    others, whence = [], ""
    if t.kind in ("person", "spared"):
        others, whence = peers(w, t.uid, trials, event["id"] + dice)
        if not others:
            return None
    worlds = w, history.replay(past.dir, t.split, step_fn, actions_at_step=False) if t.undo else w
    apply_fn = history.recorder.default_apply(past.cfg) if log else None
    sums, t0 = _Tally(past, event, t, slack), time.monotonic()
    pairs = [_pair(event, t, worlds, others, dice + i + 1, log) for i in range(trials)]
    lanes = lambda k: [x for p in pairs[:k] for x in p]
    go = dict(apply_fn=apply_fn, systems=systems)
    said = f"{2 * trials} reruns, half of them {t.text[0].lower() + t.text[1:]}"
    plain = rerun.lane(w, change(), 0, None, log)
    rerun.together([*lanes(trials), plain], past.cfg, sums.until, progress=lambda x: tell(.4 * x, f"{said}: up to the event"), **go)
    sums.near(pairs)
    alone = t.kind == "person"
    lone = sums.like_others(pairs, "again") if alone and sums.asks_again else 0.
    clear = sums.asks_again and lone < SURE and fisher(sum(sums.again[0]), trials, sum(sums.again[1]), trials) < SURE / 3
    fresh = [rerun.lane(w, change(), dice + 500 + i, None, log) for i in range(FRESH)] if alone and clear else []
    if fresh:
        rerun.together(fresh, past.cfg, sums.until, progress=lambda x: tell(.4, f"{said}: up to the event"), **go)
    looks = [k for k in LOOKS if k < trials] + [trials]
    until, m, t1, spent = max(event["step"] + years * YEAR, sums.until), 0, time.monotonic(), 0.
    budget_s = max(budget_s - (t1 - t0), 0.)
    for look in looks:
        # a full round is finished or not begun: half a round would favour whatever is quick to rerun
        if m and (look - m) / m * spent > budget_s - spent:
            break
        until = rerun.together(lanes(look), past.cfg, until, least=min(event["step"] + 5 * YEAR, until), deadline=None if m else t1 + budget_s,
                               progress=lambda x, a=m, b=look: tell(.4 + .6 * (a + (b - a) * x) / trials, f"{said}: what became of the place"), **go)
        sums.far(pairs[:look], until)
        m, spent, p = look, time.monotonic() - t1, sums.tests()
        # everything that could have been taken for a finding counts against each finding
        fair = holm(p, {k: n_tries * (1 if k == "again" else len(looks)) for k in p})
        thread = sums.asks_again and fair["again"] < SURE <= lone
        if alone:
            fair = {k: v if k != "again" and clear else max(v, lone if k == "again" else sums.like_others(pairs, k)) for k, v in fair.items()}
        slow = [k for k in p if k != "again"]
        if any(fair[k] < SURE for k in slow) or min(p[k] for k in slow) > .5:
            break
    n, spent, fair = trials, time.monotonic() - t0, {k: float(f"{v:.3g}") for k, v in fair.items()}
    k0, k1 = sum(sums.again[0]), sum(sums.again[1])
    e0, e1 = sum(sums.early[0]), sum(sums.early[1])
    lost = sums.asks_again and not sums.came(plain)
    v = judge(k1, n, k0, n, p=fair["again"]) if sums.asks_again and not lost else {"verdict": "unclear", "p": 1.}
    if v["verdict"] == "needed" and e0:
        ever = [sum(map(max, *x)) for x in zip(sums.again, sums.early, strict=True)]
        if 2 * e0 > n or fisher(ever[0], n, ever[1], n) >= SURE:
            v["verdict"] = "sooner" if fisher(e0, n, e1, n) < SURE else "unclear"
    if thread and v["verdict"] == "unclear" and not lost:
        v["verdict"] = "thread"
    only_early = sum(b and not a for a, b in zip(sums.again[0], sums.early[0], strict=True))
    mid = lambda x: float(np.median(x))
    d = {"change": t.text, "kind": t.kind, "cause": t.cause, "without_uid": t.uid, "reruns": n, "reruns_far": m, "same": k0, "with_same": k1, **v,
         "early": only_early, "with_early": sum(b and not a for a, b in zip(sums.again[1], sums.early[1], strict=True)), "comes_back": None if not sums.asks_again else not lost, "whence": whence, "window": slack,
         "fresh": sum(map(sums.came, fresh)), "fresh_trials": len(fresh), "p_bystander": float(f"{lone:.3g}"),
         "outcome": sums.outcome, "never": sums.never, "place": sums.name, "years": round((until - event["step"]) / YEAR),
         "people": mid(sums.people[0]), "with_people": mid(sums.people[1]), "around": mid(sums.around[0]), "with_around": mid(sums.around[1]),
         "each_people": sums.people, "each_again": [[int(x) for x in s] for s in sums.again] if sums.asks_again else None,
         "p_people": fair["people"], "raw_p_people": float(f"{p['people']:.3g}"),
         "without_range": [round(x, 2) for x in span(k0, n)], "with_range": [round(x, 2) for x in span(k1, n)],
         "split_step": t.split, "from_step": sums.after, "until_step": sums.until, "seconds": round(spent, 1)}
    if sums.best >= 0:
        d.update(machine=sum(sums.machine[0]), with_machine=sum(sums.machine[1]), does=_DOES[sums.best], p_machine=fair["machine"])
    return d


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


def why(event, run_dir, *, trials=20, budget_s=240., max_tries=1, lead=LEAD, years=20, slack=None, dice=0, progress=None, save=True, only=None,
        systems=None, step_fn=None):
    """Counterfactual answer for one event (dict or id) of a recording.

    trials     reruns per side. All pass the event; only as many as it takes are carried on for `years`
    budget_s   seconds of rerunning over all changes tried (compiling comes on top, once). When they run short, first the
               years looked ahead shrink (never below five), then the number of reruns
    max_tries  how many different changes to test; the threshold for a claim is tightened accordingly
    years      how far past the event to look
    dice       another number gives other luck: to check a finding on reruns that had no part in finding it
    progress   called with (share done 0..1, text)
    only       a list of Try to test instead of the usual ones
    systems, step_fn   for recordings of another world than kindling.world: its systems (see rerun) and its w -> w
    Returns, and saves in why.json, {text, headline, chain, trials, same, without_uid} and the numbers behind them (see `_ask`;
    with_*: the reruns that lost something else instead). `same` of `trials` is how often it still happened without the thing.
    trials is 0 when these reruns do not bear out any claim about that, so that nobody reads one into the bare counts: `text`
    and `verdict` then say what they do show, and `reruns` how many there were. tries: all changes tested.
    """
    t0 = time.monotonic()
    past = _Past(run_dir)
    event = _find(past, event)
    tell = progress or (lambda share, text: None)
    chain = [x["id"] for x in _chain(event, past.events)]
    base = {"text": "", "headline": "", "chain": [*sorted(chain), event["id"]], "trials": 0, "same": 0, "without_uid": -1}
    if only is None:
        tell(0., "going back to the time before it")
        moved = event["kind"] in ("site_founded", "site_abandoned") and event["step"] > past.step0
        tries = _tries(past, event, lead, past.pathfinder(event, step_fn) if moved else None)[:max_tries]
    else:
        tries = only
    if slack is None:
        slack = YEAR if event["kind"] in _SLOW else K.STEPS_PER_SEASON
    done, log = [], store.read_json(past.dir / "actions.json", [])
    for i, t in enumerate(tries):
        left = max(budget_s - sum(d["seconds"] for d in done), 0.) / (len(tries) - i)
        d = _ask(past, event, t, dice=1000 * dice, trials=trials, budget_s=left, years=years, slack=slack, n_tries=len(tries), log=log, step_fn=step_fn,
                 systems=systems, tell=lambda x, s, i=i: tell(min((i + x) / len(tries), 1.), s))
        if d:
            done.append(d)
    if not done:
        return _save(past, event, {**base, "text": _text(event, past.book)}, save)
    for d in done:
        d["headline"], d["text"], d["verdict"] = answer.tell(d, past.book.person(d["without_uid"]) if d["without_uid"] >= 0 else "")
    best = min(done, key=lambda d: (d["verdict"] not in answer.CLEAR, min(d["p"], d["p_people"], d.get("p_machine", 1.)), done.index(d)))
    text = " ".join([best["text"], *(d["headline"] for d in done if d is not best)])
    counts = best["verdict"] in ("needed", "held_back", "anyway", "changed") and best["each_again"] is not None
    ans = {**base, **{k: v for k, v in best.items() if k != "kind"}, "text": text, "trials": best["reruns"] if counts else 0,
           "with_trials": best["reruns"], "seconds": round(time.monotonic() - t0, 1), "tries": done}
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
