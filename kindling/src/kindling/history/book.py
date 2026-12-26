"""The written side of a recording: people, places, peoples, designs, materials and events as JSON.

Everything here is plain Python fed by the notes of `observe.py` in step order. `Book.load` rebuilds the same state from
the files, cut off at any step, which is how branches and resumed runs continue one unbroken story.
Extra keys beyond docs/CONTRACTS.md are additions only: cast.folk/seen_step/people/site_uid, sites.folk, designs.mass/
source/what, events.act/site2_uid, mats.name/found_step, and the file peoples.json. For split and merge, events.uid is the
one who acts: who leaves, or who joins.
"""
import collections
import math
import sys
from pathlib import Path
import jax
import numpy as np
from ..core import config as K
from ..core import names as I
from ..core.grid import make_grid
from . import names, store

YEAR = K.STEPS_PER_YEAR
LIVING = ["wood", "fibre", "grain", "meat"]
_PERSON_SITE = {"leader_rises", "leader_dies"}
_ROOTS = {"split", "merge", "raid", "conquest"}
_ACTOR_B = {"split", "merge"}     # `lead` gives a = the root that was left or joined, b = the one who left or joined
_WITHIN_WEEK = dict(god_act=0, raid=2, conquest=3, leader_dies=4, split=5, merge=6, collapse=7, leader_rises=8)
_DESIGN_PERSON = {"invention", "first_of_kind", "knowhow_lost"}
_DESIGN_SITE = {"machine_built", "machine_burst", "machine_worn_out"}
_SITE = {"site_founded", "site_abandoned", "famine", "cold_deaths", "epidemic", "mine_dry", "pop_record", "collapse",
         "first_people"}
_NATURE = {"quake", "eruption", "flood", "drought", "freeze", "fire", "meteor"}

# Plain weight of each kind when nothing better ranks events (kindling.watcher does it by surprise).
_WEIGHT = dict(first_people=1, site_founded=.45, site_abandoned=.5, invention=.5, first_of_kind=.9, machine_built=.15,
               machine_burst=.5, machine_worn_out=.1, knowhow_lost=.65, famine=.6, cold_deaths=.55, epidemic=.65, quake=.6,
               eruption=.85, flood=.5, drought=.5, freeze=.45, fire=.4, leader_rises=.35, leader_dies=.45, split=.75,
               merge=.6, raid=.55, conquest=.85, mine_dry=.5, trade_opened=.4, new_material=.8, pop_record=.35, god_act=.9,
               meteor=1, collapse=1)
_MAKES = dict(crush="crusher", cut="cutter", lift="water lifter", warm="heater", smelt="furnace", haul="hauler",
              press="press", spin="spinner")
_ORDINAL = ["", "second ", "third ", "fourth ", "fifth ", "sixth ", "seventh ", "eighth ", "ninth "]


def year(step):
    return f"year {int(step) // YEAR + 1}"


def _r(x, n=4):
    """Floats for JSON: n significant digits, never NaN."""
    x = float(x)
    return float(f"{x:.{n}g}") if math.isfinite(x) else 0.


def _finite(x):
    x = np.asarray(x)
    return np.clip(np.nan_to_num(x), -1e30, 1e30) if x.dtype.kind == "f" else x


def _nest(a, n=4):
    a = np.asarray(a, np.float64)
    return [_nest(v, n) for v in a] if a.ndim > 1 else [_r(v, n) for v in a]


def power_source(effect, power, fuel, crew):
    """What drives a machine, read off the workshop probes: what it does in still air tells hand and fire from water
    and wind."""
    p = np.asarray(power) + np.asarray(effect).sum(1) * 1e-6
    still, water, wind = p[0], max(p[1], p[2]), max(p[3], p[4])
    if max(water, wind) > 1.2 * still + 1e-9:
        return "river" if water >= wind else "wind"
    if crew > 0 and still > 0 and np.asarray(fuel)[0] <= 0:
        return "hand"
    return "fire" if np.asarray(fuel).max() > 0 else ""


class Book:
    def __init__(self, seed=0, cfg=None, max_events_per_frame=24, describe=None, describe_design=None, describe_material=None,
                 describe_action=None):
        self.seed, self.cfg, self.cap = seed, cfg, max_events_per_frame
        self.describe, self.describe_design, self.describe_material = describe, describe_design, describe_material
        self.describe_action = describe_action
        self.cast, self.sites, self.designs, self.peoples = {}, {}, {}, {}
        self.events, self.mats, self.waiting = [], [], []
        self.enc = {"cast": {}, "sites": {}, "designs": {}, "events": {}}   # encoded lines, rebuilt only when changed
        self.touched = {k: set() for k in self.enc}
        self.changed = {"cast", "sites", "designs", "events", "peoples"}
        self.deeds = collections.defaultdict(list)    # uid -> [(weight, step, text)]
        self.kinds = collections.Counter()
        self.made = collections.Counter()             # (maker, noun) -> count, for "second"
        self.born_of = {}                             # design id -> event id of its invention
        self.rose = {}                                # person uid -> event id
        self.root2pid, self.site2pid, self.present = {}, {}, set()
        self.steps_ended = {}                         # site uid -> step from a site_abandoned event
        self._spots = None                            # (uids, unit vectors) of the living sites
        self.dropped = 0
        self.warned = set()
        self.buried = set()                           # uids whose leader_dies has been told
        self.pop = {}                                 # site uid -> people at the last frame, for the watcher's scores
        self.kids = collections.defaultdict(set)      # uid -> recorded children, whose text names them

    # --- lookups, also handed to watcher.describe_event as its context -------------------------------------------------
    def person(self, uid):
        return self.cast[uid]["name"] if uid in self.cast else names.person(uid, 0., self.seed) if uid >= 0 else "nobody"

    def site(self, uid):
        return self.sites[uid]["name"] if uid in self.sites else "the wilds" if uid < 0 else names.site(uid, 0., self.seed)

    def design(self, i):
        return self.designs[i]["name"] if i in self.designs else "a forgotten machine"

    def material(self, slot):
        return next((m["name"] for m in reversed(self.mats) if m["slot"] == slot), "an unknown stuff")

    def people(self, root_uid):
        """Name of the people led by this person, or led by them last."""
        pid = self.root2pid.get(root_uid)
        return self.peoples[pid]["name"] if pid is not None else f"{self.person(root_uid)}'s followers"

    def _touch(self, what, key):
        self.touched[what].add(key)
        self.changed.add(what)

    # --- facts --------------------------------------------------------------------------------------------------------
    def add_person(self, uid, born, mum, site_uid, folk, temper, step, live=True):
        uid = int(uid)
        if uid < 0:
            return
        c = self.cast.get(uid)
        if c is None or c.get("stub"):
            old = c or {}             # a stub's name has been used already, so it stays
            self.cast[uid] = c = {"name": old.get("name") or names.person(uid, float(folk), self.seed), "born_step": int(born),
                                  "died_step": None, "mum": int(mum), "temper": [_r(t, 3) for t in temper], "text": "",
                                  "folk": _r(folk, 4), "seen_step": min(int(step), old.get("seen_step", int(step))),
                                  "site_uid": int(site_uid)}
            if "people" in old:
                c["people"] = old["people"]
            self._touch("cast", uid)
            self._kin(uid)
        if not live and c["died_step"] is None:
            self.died(uid, step)

    def _kin(self, uid):
        mum = self.cast[uid]["mum"]
        if mum >= 0:
            self.kids[mum].add(uid)
        for k in self.kids.get(uid, ()):
            self._touch("cast", k)

    def stub(self, uid, folk, step):
        """Someone pointed at but never met (planets with more leaders than the cast holds)."""
        if uid >= 0 and uid not in self.cast:
            self.cast[uid] = {"name": names.person(uid, float(folk), self.seed), "born_step": None, "died_step": None,
                              "mum": -1, "temper": [0.] * K.N_TEMPER, "text": "", "folk": _r(folk), "seen_step": int(step),
                              "site_uid": -1, "stub": True}
            self._touch("cast", uid)
            self._kin(uid)

    def died(self, uid, step):
        c = self.cast.get(int(uid))
        if c is not None and c["died_step"] is None:
            c["died_step"] = int(step)
            self._touch("cast", int(uid))

    def add_site(self, uid, cell, founded, folk):
        uid = int(uid)
        if uid not in self.sites:
            self.sites[uid] = {"name": names.site(uid, float(folk), self.seed), "cell": int(cell),
                               "founded_step": int(founded), "ended_step": None, "folk": _r(folk)}
            self._touch("sites", uid)

    def add_design(self, d):
        i = int(d["id"])
        if i < 0 or i in self.designs:
            return
        prof, block = jax.tree.map(_finite, d["prof"]), d["design"]
        eff = np.asarray(prof.effect)
        # the effect it is best at, relative to a useful week's work of each kind
        useful = np.array([5, 5, 1, 5, 1, 1, 1, .1])
        best = eff.max(0) / useful
        noun = _MAKES[I.EFFECTS[int(best.argmax())]] if best.max() > 0 else "contraption"
        src = power_source(eff, prof.power, prof.fuel, float(prof.crew))
        what = f"{src} {noun}".strip()
        maker, step = int(d["maker_uid"]), int(d["step"])
        k = self.made[maker, what]
        self.made[maker, what] += 1
        nth = _ORDINAL[k] if k < len(_ORDINAL) else f"{k + 1}th "
        name = f"{self.person(maker)}'s {nth}{what}" if maker >= 0 else what
        text = ""
        if self.describe_design:
            text = self._try("describe_design", self.describe_design, block, prof) or ""
        if not text:
            e = int(best.argmax())
            unit = ["t crushed a week", "t cut a week", "thousand tonne-metres of water lifted a week", "kW of warmth",
                    "t smelted a week", "kW of pull", "t pressed a week", "t spun a week"][e]
            n = int((np.asarray(block.part) > 0).sum())
            text = f"{n} parts" + (f"; up to {_r(eff[:, e].max(), 3)} {unit}" if best.max() > 0 else "")
        mass = np.asarray(prof.mass)
        flat = lambda x: [int(v) for v in np.asarray(x).reshape(-1)]
        self.designs[i] = {"id": i, "name": name, "text": text, "step": step, "site_uid": int(d["site_uid"]),
                           "maker_uid": maker, "parent": [int(p) for p in d["parent"] if p >= 0],
                           "part": flat(block.part), "orient": flat(block.orient), "mat": flat(block.mat),
                           "omega": [_r(v, 3) for v in np.asarray(prof.omega).reshape(-1)], "effect": _nest(eff),
                           "temp": _nest(prof.temp), "fuel": _nest(prof.fuel), "crew": _r(prof.crew),
                           "life": _r(prof.life), "burst": _r(prof.burst), "power": _nest(prof.power),
                           "source": src, "what": what, "mass": {int(m): _r(mass[m], 3) for m in np.nonzero(mass > 0)[0]}}
        self._touch("designs", i)

    def set_mats(self, m, frame):
        for s in np.nonzero(m["alive"])[0]:
            last = next((x for x in reversed(self.mats) if x["slot"] == s), None)
            p = _finite(m["props"][s])
            props = _nest(p, 5)
            if last and last["props"] == props and last["src"] == [int(v) for v in m["src"][s]]:
                continue
            text = self.describe_material and self._try("describe_material", self.describe_material, p)
            self.mats.append({"slot": int(s), "alive_from_frame": int(frame), "text": text or self._plain_stuff(p),
                              "props": props, "src": [int(v) for v in m["src"][s]], "found_step": int(m["found"][s]),
                              "name": last["name"] if last else LIVING[s] if s < 4 else names.mineral(int(s), self.seed)})

    @staticmethod
    def _plain_stuff(p):
        P = I.P
        words = ["light" if p[P["density"]] < 1500 else "heavy" if p[P["density"]] > 6000 else None,
                 "soft" if p[P["hardness"]] < 3 else "hard" if p[P["hardness"]] > 6 else None,
                 "brittle" if p[P["toughness"]] < .2 else "tough" if p[P["toughness"]] > .7 else None]
        s = " ".join(w for w in words if w) or "plain"
        tail = "that burns" if p[P["energy"]] > 1 else f"that melts at {round(float(p[P['melt']]), -1):.0f} C"
        return f"a{'n' if s[0] in 'aeiou' else ''} {s} stuff {tail}"

    # --- step notes ---------------------------------------------------------------------------------------------------
    def notes(self, o, n, acted=False):
        """Take in the first n steps of `observe` output (numpy). acted: these come from a god action at that step; the
        action itself, or just True."""
        N = K.EVENTS_PER_STEP
        for t in range(n):
            step = int(o["step"][t])
            who, new = o["who"], o["new"]
            for r in np.nonzero(who["i"][t, :, 0] >= 0)[0]:
                u, born, mum, su = who["i"][t, r]
                f = who["f"][t, r]
                self.add_person(u, born, mum, su, f[0], f[1:], step, bool(who["live"][t, r]))
            for r in np.nonzero(new["id"][t] >= 0)[0]:
                self.add_design(jax.tree.map(lambda x: x[t, r], new))
            rows = [self._event(step, *(o[k][t, r] for k in ("kind", "cell", "a", "b", "mag")), bool(acted))
                    for r in range(min(int(o["n"][t]), N))]
            rows = [e for e in rows if e]
            # Events of one week are told causes first, whatever order the systems emitted them in.
            rows.sort(key=lambda e: _WITHIN_WEEK.get(e["kind"], 1))
            again = [e for e in rows if e["kind"] == "leader_dies" and e["a"] in self.buried]
            rows = [e for e in rows if e not in again]          # a god's strike is noticed by `lead` a week later
            self.buried |= {e["a"] for e in rows if e["kind"] == "leader_dies"}
            for k, e in enumerate(rows):
                if acted and rows[0]["kind"] == "god_act" and k:
                    e["_from"] = rows[:1]
                elif e["kind"] == "quake" and e["a"] >= 0:
                    source = [q for q in rows if q["kind"] == "quake" and q["a"] < 0]
                    e["_from"] = source if len(source) == 1 else []       # of two in one week, which one is not known
                if e["kind"] == "god_act" and isinstance(acted, dict):
                    self._deed(e, acted, [int(i) for i in new["id"][t] if i >= 0])
            self.waiting += rows

    def _deed(self, e, action, designs):
        """Who or what a god action was about, and what it did in words."""
        e["_said"] = self.describe_action and self._try("describe_action", self.describe_action, action)
        kind = action.get("type")
        if kind in ("strike", "inspire", "move") and e["b"] >= 0:
            e["uid"] = e["b"]
        elif kind == "gift" and self.cfg is not None:
            e["design"] = next((i for i in designs if i % self.cfg.max_designs == e["b"]), -1)

    def _event(self, step, kind, cell, a, b, mag, acted):
        kind = int(kind)
        if not 0 < kind < len(I.EVENTS):
            return None
        name, a, b = I.EVENTS[kind], int(a), int(b)
        e = {"id": -1, "step": step, "frame": 0, "kind": name, "cell": int(cell), "a": a, "b": b, "mag": _r(mag, 3),
             "score": 0., "title": "", "text": "", "uid": -1, "design": -1, "site_uid": -1, "causes": []}
        if name in _PERSON_SITE:
            e["uid"], e["site_uid"] = a, b
        elif name in _ROOTS:
            e["uid"] = b if name in _ACTOR_B else a
        elif name in _DESIGN_PERSON:
            e["design"], e["uid"] = a, b
            e["site_uid"] = self.designs[a]["site_uid"] if a in self.designs and name != "knowhow_lost" else -1
        elif name in _DESIGN_SITE:
            e["design"], e["site_uid"] = a, b
        elif name == "new_material":
            e["site_uid"] = b
        elif name in _SITE:
            e["site_uid"] = a
        elif name == "trade_opened":
            e["site_uid"], e["site2_uid"] = a, b
        elif name in _NATURE:            # the economy repeats a quake with a = a site it damaged
            e["site_uid"] = a
        if name == "site_abandoned":
            self.steps_ended[a] = step
        if acted:
            e["act"] = True
        return e

    # --- frames ---------------------------------------------------------------------------------------------------------
    def frame(self, f, step0, x, rows, cast):
        """Close a frame: x is the output of `snap` (numpy), rows and cast its live rows."""
        step = int(x["step"])
        self.set_mats(x["mats"], f)
        for r in range(len(cast)):
            u = int(cast[r, 0])
            if u not in self.cast or self.cast[u].get("stub"):
                self.add_person(u, *x["cast_i"][r], cast[r, 2], cast[r, 7], x["cast_f"][r], step)
            elif self.cast[u]["site_uid"] != int(cast[r, 2]):
                self.cast[u]["site_uid"] = int(cast[r, 2])
                self._touch("cast", u)
        for u, s in x["deaths"][x["deaths"][:, 0] >= 0]:
            self.died(u, s)
        here = set()
        for r in range(len(rows)):
            u, folk = int(rows[r, 0]), rows[r, 3]
            here.add(u)
            if u not in self.sites:
                self.add_site(u, rows[r, 1], x["founded"][r], folk)
            for p in (int(rows[r, 4]), int(rows[r, 5])):
                if p >= 0 and p not in self.cast:
                    self.stub(p, folk, step)
        for u in self.present - here:
            if self.sites[u]["ended_step"] is None:
                self.sites[u]["ended_step"] = self.steps_ended.pop(u, step)
                self._touch("sites", u)
        self.present, self._spots = here, None
        self.pop = {int(u): int(n) for u, n in rows[:, [0, 2]].tolist()} if len(rows) else {}
        self._allegiance(rows, step)
        self._publish_events(f, step0)

    def _allegiance(self, rows, step):
        """A people outlives its leaders: when a new person stands at the top, they inherit the name of the people most
        of their followers belonged to, if its old top is gone. Otherwise a new people has split off."""
        tops = {}
        for r in rows:
            if r[4] >= 0:
                tops.setdefault(int(r[4]), []).append((int(r[0]), float(r[2]), float(r[3])))
        old = self.root2pid
        now = {t: old[t] for t in tops if t in old}
        taken = set(now.values())
        fresh = sorted((t for t in tops if t not in now), key=lambda t: (-sum(p for _, p, _ in tops[t]), t))
        for t in fresh:
            tally = collections.Counter()
            for u, pop, _ in tops[t]:
                if u in self.site2pid:
                    tally[self.site2pid[u]] += pop + 1
            heir = next((p for p, _ in sorted(tally.items(), key=lambda z: (-z[1], z[0])) if p not in taken), None)
            if heir is None:
                folk = max(tops[t], key=lambda z: z[1])[2]
                heir = t if t not in self.peoples else max(self.peoples) + (1 << 24)
                self.peoples[heir] = {"name": names.people(heir, folk, self.seed), "folk": _r(folk), "founded_step": step,
                                      "ended_step": None, "roots": [], "from": tally.most_common(1)[0][0] if tally else None}
            self.peoples[heir]["roots"].append([step, t])
            self.changed.add("peoples")
            taken.add(heir)
            now[t] = heir
            if t in self.cast:
                self.cast[t]["people"] = self.peoples[heir]["name"]
                self._touch("cast", t)
        for p, v in self.peoples.items():
            end = None if p in taken else v["ended_step"] or step
            if end != v["ended_step"]:
                v["ended_step"] = end
                self.changed.add("peoples")
        # keep past tops so that events about them can still be named
        self.root2pid = {**{t: p for t, p in old.items() if t not in now and p in self.peoples and p not in now.values()}, **now}
        self.site2pid = {u: now[t] for t, ss in tops.items() for u, _, _ in ss}

    def _publish_events(self, f, step0):
        before = self.kinds.copy()       # only kept events count in the end, so that a resumed run counts the same
        for e in self.waiting:
            self.kinds[e["kind"]] += 1
            e["score"] = self._plain_score(e)
        self.kinds = before
        for e in self.waiting:
            if e["site_uid"] < 0 and e["uid"] in self.cast:
                e["site_uid"] = self.cast[e["uid"]]["site_uid"]
            self._introduce(e)
            self._word(e)
        if len(self.waiting) > self.cap:
            keep = sorted(range(len(self.waiting)), key=lambda i: (-self.waiting[i]["score"], i))[:self.cap]
            # the first of a kind stays whatever its score: later machines point back at it
            keep = sorted(set(keep) | {i for i, e in enumerate(self.waiting) if e["kind"] == "first_of_kind"})
            self.dropped += len(self.waiting) - len(keep)
            self.waiting = [self.waiting[i] for i in keep]
        for e in self.waiting:
            e["id"] = len(self.events)
            self.kinds[e["kind"]] += 1
            told = self._try("describe_event's causes", lambda: [int(c) for c in e["causes"]]) or []
            e["causes"] = [*told, *(q["id"] for q in e.pop("_from", ()))]
            e.pop("_said", None)
            e["frame"] = min(f, -(-(e["step"] - step0) // K.STEPS_PER_SEASON) + bool(e.get("act")))
            e["causes"] = sorted({c for c in [*e["causes"], *self._lineage(e)] if 0 <= c < e["id"]})
            self.events.append(e)
            self._remember(e)
            self._touch("events", e["id"])
        self.waiting = []

    def _introduce(self, e):
        """Nobody and nowhere is named without an entry: a place can be founded and given up between two frames, and a
        person can be gone from the tables before anyone looked."""
        for u in (e["site_uid"], e.get("site2_uid", -1)):
            if u >= 0 and u not in self.sites:
                born = e["step"] if e["kind"] in ("site_founded", "first_people") else e["step"] - 1
                self.add_site(u, e["cell"], born, 0.)
                self.sites[u]["ended_step"] = self.steps_ended.pop(u, e["step"])
        for u in (e["uid"], e["b"] if e["kind"] in _ROOTS else -1, e["a"] if e["kind"] in _ROOTS else -1):
            self.stub(u, 0., e["step"])

    def _lineage(self, e):
        """Links that hold by construction: a machine event needs its invention, an invention its parent designs."""
        k, d = e["kind"], e["design"]
        if k in ("invention", "first_of_kind"):
            up = self.designs.get(d, {}).get("parent", [])
            return [self.born_of[p] for p in up if p in self.born_of]
        if d >= 0:
            return [self.born_of[d]] if d in self.born_of else []        # a gift goes back to the god act that left it
        if k == "leader_dies":
            return [self.rose[e["uid"]]] if e["uid"] in self.rose else []
        return []

    def _remember(self, e):
        k, u, d = e["kind"], e["uid"], e["design"]
        if k in ("invention", "first_of_kind"):
            self.born_of.setdefault(d, e["id"])
        if k == "god_act" and d >= 0:
            self.born_of.setdefault(d, e["id"])
        if k == "leader_rises":
            self.rose[u] = e["id"]
        what = {"invention": f"made {self._own(u, d)}", "first_of_kind": f"made {self._own(u, d)}, the first of its kind",
                "leader_rises": f"rose to lead {self.site(e['site_uid'])}", "split": "broke away with their followers",
                "merge": "joined their followers to another people", "raid": "led a raid", "conquest": "led a conquest",
                "knowhow_lost": f"was the last to understand {self._own(u, d)}"}.get(k)
        if u >= 0 and what:
            self.deeds[u].append((_WEIGHT[k], e["step"], what))
            if u in self.cast:
                self._touch("cast", u)

    def _own(self, u, d):
        n, me = self.design(d), self.person(u) + "'s "
        return "their " + n[len(me):] if n.startswith(me) else n

    def _plain_score(self, e):
        return _r(_WEIGHT[e["kind"]] * (.4 + .6 * min(max(e["mag"], 0), 1)) / (1 + .25 * math.log(self.kinds[e["kind"]])), 3)

    def _word(self, e):
        e["title"], e["text"] = self._plain_text(e)
        if self.describe:
            r = self._try("describe_event", self.describe, e, self)
            if isinstance(r, (tuple, list)) and len(r) >= 2:
                r = dict(zip(("title", "text", "score", "causes"), r))
            elif isinstance(r, str):
                r = {"text": r}
            if isinstance(r, dict):
                self._try("describe_event's answer", self._take_words, e, r)

    @staticmethod
    def _take_words(e, r):
        """All or nothing, as plain JSON types: one numpy number would make every later file unwritable."""
        new = {}
        for k in ("title", "text"):
            if r.get(k):
                new[k] = str(r[k])
        if r.get("score") is not None:
            new["score"] = min(max(_r(r["score"], 3), 0.), 1.)
        if r.get("causes") is not None:
            new["causes"] = r["causes"]        # may be lazy: events of this season have no numbers yet
        e.update(new)

    def _plain_text(self, e):
        k, y = e["kind"], year(e["step"])
        who, where, what = self.person(e["uid"]), self.site(e["site_uid"]), self.design(e["design"])
        share = f"{100 * min(max(e['mag'], 0), 1):.0f}%"
        other = self.people(e["a"] if k in _ACTOR_B else e["b"]) if k in _ROOTS else ""
        us = self.people(e["uid"]) if k in _ROOTS else ""
        t = {"first_people": (f"First people at {where}", f"People settle {where}."),
             "site_founded": (f"{where} founded", f"People leave home and settle {where}."),
             "site_abandoned": (f"{where} abandoned", f"Nobody lives at {where} any more."),
             "invention": (f"{who} makes {self._own(e['uid'], e['design'])}", f"At {where}, {who} works out {self._own(e['uid'], e['design'])}."),
             "first_of_kind": (f"New kind of machine: {what}", f"At {where}, {who} makes a machine unlike any before it."),
             "machine_built": (f"{where} builds {what}", f"{what} goes to work at {where}."),
             "machine_burst": (f"{what} bursts at {where}", f"{what} fails violently at {where}."),
             "machine_worn_out": (f"{what} wears out", f"The last of {what} at {where} is worn out."),
             "knowhow_lost": (f"{what} forgotten", f"{who} was the last who understood {what}."),
             "famine": (f"Famine at {where}", f"Hunger kills {share} of {where}."),
             "cold_deaths": (f"Killing cold at {where}", f"Cold kills {share} of {where}."),
             "epidemic": (f"Sickness at {where}", f"Sickness spreads through {where}."),
             "leader_rises": (f"{who} leads {where}", f"{who} now has the most say at {where}."),
             "leader_dies": (f"{who} dies", f"{who}, who led {where}, is dead."),
             "split": (f"{who} breaks away", f"{who} and those who follow them leave {other}."),
             "merge": (f"{who} joins {other}", f"{who} brings their followers into {other}."),
             "raid": (f"{us} raid {other}", f"{who} sends fighters against {other}."),
             "conquest": (f"{us} conquer {other}", f"{who} takes over {other}."),
             "mine_dry": (f"{where} runs out of ore", f"The ore in reach of {where} is spent."),
             "trade_opened": (f"{where} trades with {self.site(e['b'])}", f"Goods start to move between {where} and {self.site(e['b'])}."),
             "new_material": (f"New material: {self.material(e['a'])}", f"{where} makes {self.material(e['a'])} for the first time."),
             "pop_record": (f"{where} has never been larger", f"{where} grows to its largest yet."),
             "collapse": (f"{where} collapses", f"{where} falls apart."),
             "god_act": ("A hand from outside", e.get("_said") or "Something changed that no cause on this planet explains."),
             }.get(k)
        if t is None or k == "god_act":
            near = f"damages {where}" if e["site_uid"] >= 0 and k in _NATURE else self._near(e["cell"])
            word = {"freeze": "hard freeze", "fire": "wildfire", "quake": "earthquake", "meteor": "meteor strike"}.get(k, k)
            t = (f"{t[0]} {near}", t[1]) if t else (f"{word} {near}", f"{word} {near}.")
            if k == "god_act" and e["uid"] >= 0:
                t = (f"A hand from outside reaches {who}", f"{t[1]} It was {who} of {where}.")
            elif k == "god_act" and e["cell"] < 0:
                t = ("A hand from outside", t[1])
        title, text = (s[0].upper() + s[1:] for s in t)
        return title, f"{y[0].upper() + y[1:]}. {text}"

    def _near(self, cell):
        """Where on the map, in terms of the closest living site."""
        if cell < 0 or not self.present or self.cfg is None:
            return "in the wilds"
        xyz = make_grid(self.cfg.n_face).xyz
        if self._spots is None:
            us = np.array(sorted(self.present))
            self._spots = us, xyz[[self.sites[int(u)]["cell"] for u in us]]
        d = self._spots[1] @ xyz[cell]
        i = int(d.argmax())
        u, d = int(self._spots[0][i]), float(d[i])
        km = math.acos(min(max(d, -1.), 1.)) * K.RADIUS_KM
        return f"at {self.site(u)}" if km < 15 else f"near {self.site(u)}" if km < 60 else f"{round(km, -1):.0f} km from {self.site(u)}"

    def life(self, uid):
        """Two or three sentences on a person, only from recorded facts."""
        c = self.cast[uid]
        if c.get("stub"):
            return "Known only by name."
        t = c["temper"]
        top = sorted(range(len(t)), key=lambda i: -abs(t[i]))[:2]
        low = dict(curious="incurious", bold="timid", greedy="generous", loyal="fickle", patient="restless", harsh="gentle",
                   wander="rooted", teach="secretive")
        high = dict(wander="footloose", teach="a born teacher")
        words = [(high.get(I.TEMPERS[i], I.TEMPERS[i]) if t[i] > 0 else low[I.TEMPERS[i]]) for i in top if abs(t[i]) > .25]
        out = [" and ".join(words).capitalize() + "."] if words else []
        if c["mum"] >= 0 and c["mum"] in self.cast:
            out.append(f"Child of {self.person(c['mum'])}.")
        best = sorted(sorted(self.deeds.get(uid, []), key=lambda d: -d[0])[:4], key=lambda d: d[1])
        best = [d for n, d in enumerate(best) if not n or d[2] != best[n - 1][2]]
        for n, (_, s, x) in enumerate(best):
            again = n and x.startswith("rose to lead") and best[n - 1][2].startswith("rose to lead")
            if again:
                out[-1] = f"{out[-1][:-1]}, then {x[len('rose to lead '):]} in {year(s)}."
            else:
                out.append(f"{x[0].upper() + x[1:]} in {year(s)}.")
        if c["died_step"] is not None:
            out.append(f"Died in {year(c['died_step'])}, aged {max(0, c['died_step'] - c['born_step']) // YEAR}.")
        return " ".join(out)

    def _try(self, what, fn, *a):
        """Describers come from other packages; a fault there must not cost anyone a recording. Say so once."""
        try:
            return fn(*a)
        except Exception as e:
            if what not in self.warned:
                self.warned.add(what)
                print(f"history: {what} failed ({type(e).__name__}: {e}); using plain text", file=sys.stderr)

    # --- files --------------------------------------------------------------------------------------------------------
    def write(self, root):
        root = Path(root)
        for what in sorted(self.changed):
            if what == "peoples":
                store.write_atomic(root / "peoples.json", store.dumps(self.peoples))
                continue
            data, enc = getattr(self, what), self.enc[what]
            listed = what in ("events", "designs")
            for k in sorted(self.touched[what]):        # a set has no order, and events.json promises one
                if what == "cast":
                    data[k]["text"] = self.life(k)
                enc[k] = store.dumps(data[k]) if listed else b'"%d":' % k + store.dumps(data[k])
            self.touched[what].clear()
            keys = sorted(enc) if what == "designs" else enc
            body = b",\n".join(enc[k] for k in keys)
            store.write_atomic(root / f"{what}.json", (b"[" + body + b"]") if listed else (b"{" + body + b"}"))
        self.changed.clear()

    def load(self, root, step, last_rows, frame, mats):
        """Rebuild from the files as things stood at `step`, a frame boundary, before any god action there."""
        root = Path(root)
        rd = lambda n, d: store.read_json(root / n, d)
        past = lambda s: s if s is not None and s <= step else None
        for k, c in rd("cast.json", {}).items():
            if c["seen_step"] <= step:
                self.cast[int(k)] = {**c, "died_step": past(c["died_step"])}
                self.cast[int(k)].pop("people", None)
        for k, s in rd("sites.json", {}).items():
            if s["founded_step"] <= step:
                self.sites[int(k)] = {**s, "ended_step": past(s["ended_step"])}
        for d in rd("designs.json", []):
            if d["step"] <= step:
                self.designs[d["id"]] = d
                self.made[d["maker_uid"], d["what"]] += 1
        for u in self.cast:
            self._kin(u)
        for k, p in rd("peoples.json", {}).items():
            if p["founded_step"] <= step:
                self.peoples[int(k)] = {**p, "ended_step": past(p["ended_step"]), "roots": [r for r in p["roots"] if r[0] <= step]}
        for _, t, p in sorted((s, t, p) for p, v in self.peoples.items() for s, t in v["roots"]):
            if t in self.cast:
                self.cast[t]["people"] = self.peoples[p]["name"]
        for e in rd("events.json", []):
            if e["step"] < step or (e["step"] == step and not e.get("act")):
                self.events.append(e)
                self.kinds[e["kind"]] += 1
                self._remember(e)
                if e["kind"] == "site_abandoned":
                    self.steps_ended[e["a"]] = e["step"]
                if e["kind"] == "leader_dies":
                    self.buried.add(e["a"])
        self.mats = [m for m in mats if m["alive_from_frame"] <= frame]
        self.present = {int(r[0]) for r in last_rows}
        self.pop = {int(r[0]): int(r[2]) for r in last_rows}
        tops = {int(r[4]) for r in last_rows if r[4] >= 0}
        latest = {}
        for p, v in self.peoples.items():
            for s, t in v["roots"]:
                if (s, p) >= latest.get(t, (-1, -1)):
                    latest[t] = (s, p)
        self.root2pid = {t: p for t, (_, p) in latest.items()
                         if t in tops or (self.peoples[p]["ended_step"] is not None and self.peoples[p]["roots"][-1][1] == t)}
        self.site2pid = {int(r[0]): self.root2pid[int(r[4])] for r in last_rows if int(r[4]) in self.root2pid}
        for what in self.touched:
            v = getattr(self, what)
            self.touched[what] = set(range(len(v)) if what == "events" else v)
        self.changed = {*self.enc, "peoples"}

