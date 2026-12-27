"""What this planet has seen so far, and how each new event stands against it.

Nothing here looks ahead: an event is scored and linked from earlier ones only, so a live recording and a finished one
get the same answer.
"""
import bisect
import collections
import math
import weakref
from ..core import config as K
from ..core.grid import make_grid
from . import links, words

YEAR = K.STEPS_PER_YEAR
MEMORY = 80 * YEAR        # weeks after which a past event counts for 1/e: what nobody alive has seen is news again
OLD = .15                 # ... but never for less than this
HALF = .25                # the count given to a kind that has not happened yet
KINDS = 31
SETTLED = 400             # a planet with this much behind it: only then is a first of its kind worth full surprise

# How much a kind of event can matter to people at all. The one hand-made part of the ranking; everything else is counted.
STAKE = dict(first_people=.7, site_founded=.6, site_abandoned=.75, invention=.85, first_of_kind=.95, machine_built=.65,
             machine_burst=.75, machine_worn_out=.45, knowhow_lost=1, famine=1, cold_deaths=.95, epidemic=.9, quake=.8,
             eruption=.9, flood=.65, drought=.7, freeze=.7, fire=.55, leader_rises=.7, leader_dies=.8, split=.8, merge=.7,
             raid=.85, conquest=1, mine_dry=.75, trade_opened=.6, new_material=.7, pop_record=.7, god_act=1, meteor=1,
             collapse=.8)
# Stories found in the frames, by name: (stake, what the reader files it under)
STORY = dict(spread=.9, overtaken=1, other_use=1, extinct=.8, inventor=.85, cradle=.95, obituary=.85, one_good=1, traders=.95, kept=1, ware=.9, hub=.9,
             deep=.95, flat=.95, house=.95, comeback=.92, downfall=.92, people_rise=.95, people_fall=1, people_end=.9, eclipse=.85, restless=.85, feud=.95, feud_over=.85,
             machine_town=.95, craft_town=.85, hungry=.9, alone=.85, moving=.6, raiders=.95, bursts=.9, bursts_over=.75)
_THEME = {k: t for t, ks in dict(
    machines="invention first_of_kind machine_built machine_burst machine_worn_out knowhow_lost new_material spread overtaken other_use extinct inventor cradle obituary machine_town bursts bursts_over",
    rule="leader_rises leader_dies split merge raid conquest collapse deep flat house people_rise people_fall people_end restless raiders feud feud_over",
    living="first_people site_founded site_abandoned trade_opened pop_record famine cold_deaths epidemic mine_dry one_good traders kept ware hub comeback downfall eclipse craft_town hungry alone moving",
    ground="quake eruption flood drought freeze fire meteor").items() for k in ks.split()}
_DEADLY = {"famine", "cold_deaths", "epidemic", "raid", "machine_burst"}


class Tally:
    """A count in which old events weigh less."""
    __slots__ = ("n", "fresh", "step")

    def __init__(self):
        self.n, self.fresh, self.step = 0, 0., 0

    def at(self, step):
        return self.fresh * math.exp(-max(step - self.step, 0) / MEMORY) * (1 - OLD) + OLD * self.n

    def add(self, step):
        self.fresh = self.fresh * math.exp(-max(step - self.step, 0) / MEMORY) + 1
        self.n, self.step = self.n + 1, step


def headcount(e):
    """People concerned, worked back from `mag` where its formula in the simulation has an inverse; None otherwise."""
    k, m = e["kind"], min(max(e["mag"], 0.), .999)
    if k == "site_founded":
        return 60 * m                         # clipped at 60 there
    if k == "site_abandoned":
        return 60 * m / (1 - m)               # its largest size ever
    if k == "pop_record":
        return 300 * m / (1 - m)
    if k == "leader_rises":
        return 2 ** (12 * m) - 1              # followers
    return None


class Chronicle:
    def __init__(self, seed=0, cfg=None):
        self.cfg, self.all = cfg, Tally()
        self.kinds = collections.defaultdict(Tally)
        self.local = collections.defaultdict(Tally)              # (kind, who or where)
        self.mags = collections.defaultdict(list)                # kind -> sorted
        self.recent = collections.defaultdict(lambda: collections.deque(maxlen=2000))    # kind -> events, oldest first
        self.last_here = {}                                      # (kind, who or where) -> step
        self.partners = collections.defaultdict(set)             # site uid -> site uids it has traded with
        self.machines = {}                                       # (site uid, design) -> its machine_built, while it stands
        self.found = {}                                          # material slot -> its new_material
        self.told_ruin = None
        self.lost = {}                                           # design -> step its last knower died
        self.loud = collections.defaultdict(Tally)               # theme -> entries that scored high

    # --- places -------------------------------------------------------------------------------------------------------
    def km(self, a, b):
        """Between two cells; infinite when unknown."""
        if a < 0 or b < 0 or self.cfg is None:
            return 0. if a == b >= 0 else math.inf
        if a == b:
            return 0.
        x = make_grid(self.cfg.n_face).xyz
        return math.acos(min(max(float(x[a] @ x[b]), -1.), 1.)) * K.RADIUS_KM

    def subject(self, e):
        """Who or where an event repeats for."""
        k = e["kind"]
        if e.get("story"):
            return "site", e["site_uid"]
        if k in ("raid", "conquest", "split", "merge"):
            return tuple(sorted((e["a"], e["b"])))
        if k in ("invention", "first_of_kind", "knowhow_lost", "new_material", "god_act"):
            return None
        if k == "machine_built" or k == "machine_worn_out" or k == "machine_burst":
            return "design", e["design"]
        if e["a"] >= 0 and k not in ("leader_dies", "leader_rises"):
            return "site", e["a"]
        if e["site_uid"] >= 0:
            return "site", e["site_uid"]
        if e["cell"] < 0 or self.cfg is None:
            return "cell", e["cell"]
        return "land", *(round(3 * float(v)) for v in make_grid(self.cfg.n_face).xyz[e["cell"]])      # ~100 km patches

    # --- facts for the words ----------------------------------------------------------------------------------------------
    @staticmethod
    def name(e):
        """What an entry counts as: the story it tells, else its kind."""
        return e.get("story") or e["kind"]

    @staticmethod
    def led(book, e):
        """People below the one a leader_dies is about."""
        n = book.ranks.get(e["a"])
        if n is None:                       # mag there is 1.5 n / (n + people of the place), clipped at 1
            x = min(max(e["mag"], 0.) / 1.5, .66)
            n = x / (1 - x) * book.pop.get(e["b"], 0)
        return n

    @staticmethod
    def moved(book, e):
        """People who go along in a split or a merge; 0 when it cannot be told."""
        m, them, mover = min(max(e["mag"], 0.), 1.), book.ranks.get(e["a"]), book.ranks.get(e["b"])
        if mover is not None:
            return mover + 1
        if them is None:
            return 0
        return m * (them + 1) if e["kind"] == "split" else m / max(1 - m, .1) * them

    def again(self, e):
        """A second thought: who joins now, but left the same leader not long ago."""
        x = next((x for x in reversed(self.recent["split"]) if (x["a"], x["b"]) == (e["a"], e["b"])), None)
        return f"They had broken away {words._years(e['step'] - x['step'])} before." if x and e["step"] - x["step"] < 20 * YEAR else ""

    def fought(self, e):
        """Whether a conquest came with a raid. A leader who sees no hope gives in, and then `lead` tells of no raid."""
        return any((x["step"], x["a"], x["b"], x["cell"]) == (e["step"], e["a"], e["b"], e["cell"]) for x in reversed(self.recent["raid"]))

    @staticmethod
    def place_at(book, cell, step):
        """Uid of the place that stood on a cell in that week; -1 for none, or for two between which nothing tells."""
        u = [u for u, s in book.sites.items() if s["cell"] == cell and s["founded_step"] <= step and (s["ended_step"] is None or s["ended_step"] >= step)]
        return u[0] if len(u) == 1 else -1

    @staticmethod
    def whose(book, uid, step):
        """Number of the people someone led in a given week, by the tables of its season; -1 if they led none."""
        end = -(-step // K.STEPS_PER_SEASON) * K.STEPS_PER_SEASON
        return max(((s, p) for p, v in book.peoples.items() for s, t in v["roots"] if t == uid and s <= end), default=(0, -1))[1]

    def visits(self, book, e):
        """Every time the people of e.a have come for the place of e, up to that week, as [step, fought, taken], oldest first.
        Ten quiet years end the row. Counted by people and place, for leaders die and are replaced while it goes on."""
        place, who, out = self.place_at(book, e["cell"], e["step"]), self.whose(book, e["a"], e["step"]), {}
        for k, i in (("raid", 1), ("conquest", 2)):
            for x in self.recent[k]:
                if x["cell"] == e["cell"] and x["step"] <= e["step"] and (x["a"] == e["a"] or who >= 0 and self.whose(book, x["a"], x["step"]) == who) \
                        and self.place_at(book, x["cell"], x["step"]) == place:
                    out.setdefault(x["step"], [x["step"], False, False])[i] = True
        rows = [out[s] for s in sorted(out)]
        cut = max((i for i in range(1, len(rows)) if rows[i][0] - rows[i - 1][0] > 10 * YEAR), default=0)
        return rows[cut:] if not rows or e["step"] - rows[-1][0] <= 10 * YEAR else []

    def bursts(self, design, site, step):
        """Every time copies of a machine have burst at a place, up to that week, oldest first. Ten quiet years end the row."""
        rows = [e for e in self.recent["machine_burst"] if (e["design"], e["site_uid"]) == (design, site) and e["step"] <= step]
        cut = max((i for i in range(1, len(rows)) if rows[i]["step"] - rows[i - 1]["step"] > 10 * YEAR), default=0)
        return rows[cut:] if not rows or step - rows[-1]["step"] <= 10 * YEAR else []

    def foes(self, book, e):
        """The last raid between the peoples of two sites, if any."""
        p, q = book.site2pid.get(e["a"]), book.site2pid.get(e["b"])
        if p is None or q is None or p == q:
            return None
        return next((x for x in reversed(self.recent["raid"]) if {book.root2pid.get(x["a"]), book.root2pid.get(x["b"])} == {p, q}), None)

    def ruin(self, book, e):
        """(step it was left, uid) of the last place that stood on this very ground."""
        old = [(s["ended_step"], u) for u, s in book.sites.items() if s["ended_step"] is not None and s["ended_step"] < e["step"]
               and u != e["site_uid"] and s["cell"] == e["cell"]]
        return max(old, default=None)

    # --- too small to tell -------------------------------------------------------------------------------------------------
    def small(self, e, book, pop, far):
        """True for the daily bread: it is counted, and shows up in entries about many of them, but gets none of its own."""
        k, m = e["kind"], e["mag"]
        total = sum(pop.values()) if pop else 0
        if k == "raid" and any(x["kind"] == "conquest" and (x["step"], x["a"], x["b"], x["cell"]) == (e["step"], e["a"], e["b"], e["cell"]) for x in book.waiting):
            return True                            # its outcome is told instead
        if k == "site_founded" and book.home_of(e["site_uid"]) is not None:
            if any(x["kind"] == "site_abandoned" and x["a"] == book.home_of(e["site_uid"]) and not self.small(x, book, pop, far) for x in book.waiting):
                return True                        # a whole place that moves is one story, told of the place they left
        if k in ("raid", "conquest") and not e.get("act") and total:
            here = pop.get(self.place_at(book, e["cell"], e["step"]))
            if here is not None and here < max(10, .02 * total):
                return True                        # a few huts change hands, even if it is the first time
        if e.get("act") or not total or not self.mags[k] or k in ("god_act", "meteor", "pop_record"):
            return False
        if k == "first_people":
            return True                            # the first one told names them all
        if k in ("famine", "cold_deaths"):
            here = pop.get(e["a"], 0)              # a hamlet that loses a handful
            return here < 15 and m / max(1 - m, .02) * here < 6 and m <= self.mags[k][-1]
        if k == "raid":
            return any(x[0] < e["step"] for x in self.visits(book, e))     # the row it belongs to is told instead (stories.feud)
        if k == "knowhow_lost":
            # nothing anyone will miss: another machine that people understand does the same as well, and stands somewhere
            d = book.designs.get(e["design"])
            return bool(d) and "effect" in d and book.copies.get(d["id"], 0) <= 2 and any(
                x["id"] != d["id"] and "effect" in x and words.best(x)[0] == words.best(d)[0] and words.best(x)[1] >= words.best(d)[1]
                and x["id"] not in self.lost and book.copies.get(x["id"], 0) > 0 for x in book.designs.values())
        if k == "conquest":
            return any(x[2] and x[0] < e["step"] for x in self.visits(book, e))
        many = max(.15 * total, 20)
        sub = self.subject(e)
        lately = e["step"] - self.last_here.get((k, sub), -10 ** 9)
        if k in ("split", "merge"):
            n = self.moved(book, e)
            return n < many or (n < .3 * total and lately < 5 * YEAR)
        if k == "leader_rises":
            was = next((x for x in reversed(self.recent[k]) if x["a"] == e["a"] and "id" in x), None)
            return headcount(e) < 2 * many or (was is not None and e["step"] - was["step"] < 10 * YEAR and headcount(e) < 1.5 * headcount(was))
        if k == "leader_dies":
            return self.led(book, e) < 1.5 * many and not any(d.get("maker_uid") == e["a"] and book.copies.get(i, 0) >= 5 for i, d in book.designs.items())
        if k == "collapse":
            # the death or the split that did it has been told already
            told = any(x["step"] >= e["step"] - 13 and "id" in x and book.cast.get(x["a"], {}).get("site_uid") == e["a"] for q in ("leader_dies", "split") for x in list(self.recent[q])[-12:])
            return told or 40 * m / max(1 - m, .02) < (many if m > self.mags[k][-1] else .4 * total) or lately < 10 * YEAR
        if k == "site_founded":
            if self.near(book, e)[0] >= 60:
                return False
            back = self.ruin(book, e)
            return not (back and e["step"] - back[0] >= 40 * YEAR and not self.reborn(e)) and headcount(e) < max(many, 40)
        if k == "site_abandoned":
            born = book.sites.get(e["site_uid"], {}).get("founded_step", e["step"])
            old = e["step"] - born
            return not (headcount(e) >= max(many, .25 * total) or (old >= 40 * YEAR and headcount(e) >= 25))
        if k == "machine_built":
            d = book.designs.get(e["design"])
            lately = any("id" in x and e["step"] - x["step"] < 5 * YEAR for x in list(self.recent[k])[-200:])
            return not (d and (k, sub) not in self.local and e["step"] - d["step"] >= 30 * YEAR) or lately
        if k == "machine_burst":
            return bool(self.bursts(e["design"], e["site_uid"], e["step"]))       # the row it belongs to is told instead (stories.bursts)
        if k == "machine_worn_out":
            return m <= .5 or book.copies.get(e["design"], 0) > 1
        if k in ("invention", "first_of_kind"):
            return words.routine(e, self, book)
        if k == "eruption":
            return links.eruption_size(e) < .4 and far > 40
        if k == "new_material":
            x = next((y for y in reversed(book.mats) if y["slot"] == e["a"]), None)
            mine = book.plain_stuff(e["a"])
            return x is not None and any(y["slot"] != e["a"] and y["slot"] >= 4 and y.get("found_step", 0) < e["step"] and book.plain_stuff(y["slot"]) == mine for y in book.mats)
        if k == "trade_opened":
            return not self.foes(book, e) or lately < 10 * YEAR
        if k == "quake":
            return (m < .2 or m < .5 and lately < 10 * YEAR or pop.get(e["a"], 0) < max(25, .05 * total)) if e["a"] >= 0 else (far > 150 or m <= self.mags[k][-1])
        if k in ("flood", "fire", "drought", "freeze"):
            return far > 40 or (lately < 20 * YEAR and m <= self.mags[k][-1])
        if k == "epidemic":
            return lately < 20 * YEAR and m <= self.mags[k][-1]
        return False

    def reborn(self, e):
        """Old ground is settled again all the time on a full planet: news once in ten years."""
        last = self.told_ruin
        if last is not None and e["step"] - last < 10 * YEAR:
            return True
        self.told_ruin = e["step"]
        return False

    def near(self, book, e):
        return words.nearest(self, book, e["cell"], e["step"], e["site_uid"])

    # --- surprise -----------------------------------------------------------------------------------------------------
    def rarity(self, e):
        """1 for something never seen on a planet with much behind it, towards 0 for its daily bread. In the first years
        everything is new and nothing is a surprise yet."""
        step, k, sub = e["step"], self.name(e), self.subject(e)
        total = self.all.at(step) + KINDS * HALF
        seen = self.kinds[k].at(step)
        if sub is not None and (k, sub) in self.local:
            seen += min(4 * self.local[k, sub].at(step), seen)      # the same again in the same place is staler still
        return min(max(math.log(total / (seen + HALF)) / math.log(max(total, SETTLED) / HALF), 0.), 1.)

    def extremity(self, e):
        """1 for the largest of its kind so far, 0 for the smallest, on a log scale: the top tenth of many is not a
        record. With little past, `mag` itself decides."""
        m, past = min(max(e["mag"], 0.), 1.), self.mags[self.name(e)]
        lo, hi = bisect.bisect_left(past, e["mag"]), bisect.bisect_right(past, e["mag"])
        above = len(past) - .5 * (lo + hi)
        n = len(past) + 2
        return min(max(math.log((above + 1.5 * (1 - m) + .3) / n) / math.log(.3 / n), 0.), 1.)

    def reach(self, e, pop=None, book=None):
        """0..1, the share of the planet's people it touches on a log scale; .5 when nobody can say."""
        n = e.get("_touch")
        site = pop.get(e["site_uid"]) if pop else None
        total = sum(pop.values()) if pop else 0
        if n is None and total and book is not None and not e.get("story"):
            n = self.led(book, e) if e["kind"] == "leader_dies" else self.moved(book, e) if e["kind"] in ("split", "merge") else \
                pop.get(self.place_at(book, e["cell"], e["step"])) if e["kind"] in ("raid", "conquest") else None
        if n is None:
            n = headcount(e)
        if n is None and site is not None:
            n = site * (min(max(e["mag"], 0.), 1.) if e["kind"] in _DEADLY else 1.)
        if n is None:
            return .5
        # half by share, half by order of magnitude: ten people of a hundred matter, ten of ten thousand hardly
        n, total = max(n, 0.), max(total, n, 1.)
        return min(.5 * math.sqrt(n / total) + .5 * math.log1p(n) / math.log1p(max(total, 400.)), 1.)

    def tired(self, e):
        """1 for a subject not heard of lately, less when the loud news has mostly been of this sort."""
        t = _THEME.get(self.name(e))
        mine = self.loud[t].at(e["step"]) if t else 0
        rest = max((self.loud[x].at(e["step"]) for x in ("machines", "rule", "living", "ground") if x != t), default=0)
        return 1 / (1 + .5 * max(mine - rest - 2, 0) / (rest + 6))

    @staticmethod
    def worth(e, book):
        """What a new machine adds, or one that spreads: less than 1 when another already does the same work better."""
        if book is not None and e.get("story") == "spread":
            me = words.best(book.designs[e["design"]])
            top = max(x for i, x in (words.best(d) for d in book.designs.values() if "effect" in d) if i == me[0])
            return min(1., .6 + .4 * 1.2 * me[1] / max(top, 1e-9))
        if book is None or e["kind"] not in ("invention", "first_of_kind") or "effect" not in book.designs.get(e["design"], {}):
            return 1.
        old = words.relatives(book, e["design"], e["step"])
        return 1. if not old else min(1., .6 + .4 * words.best(book.designs[e["design"]])[1] / words.best(old[0])[1] / 1.2)

    def score(self, e, pop=None, far=0., book=None):
        """far: km from the event to the nearest people."""
        s = .5 * self.rarity(e) + .25 * self.extremity(e) + .25 * self.reach(e, pop, book)
        dims_all = e["kind"] == "eruption" and links.eruption_size(e) >= .4 and math.isfinite(far)
        s *= 1 if dims_all else .4 + .6 / (1 + (max(far - 15, 0) / 60) ** 2)
        s *= (STORY.get(e["story"], .8) if e.get("story") else STAKE.get(e["kind"], .7)) * self.worth(e, book)
        return max(s * self.tired(e), .7 if e["kind"] == "god_act" else 0.)

    # --- memory -------------------------------------------------------------------------------------------------------
    def learn(self, e, score=None):
        """score: what it was told with; None for what was not told at all."""
        k, step, sub = self.name(e), e["step"], self.subject(e)
        if score is not None and score > .4 and k in _THEME:
            self.loud[_THEME[k]].add(step)
        self.kinds[k].add(step)
        if sub is not None:
            self.local[k, sub].add(step)
            self.last_here[k, sub] = step
        bisect.insort(self.mags[k], e["mag"])
        if e.get("story"):
            return
        self.all.add(step)
        self.recent[k].append(e)
        if k == "trade_opened":
            self.partners[e["a"]].add(e["b"])
            self.partners[e["b"]].add(e["a"])
        elif k == "machine_built":
            self.machines[e["site_uid"], e["design"]] = e
        elif k == "machine_worn_out":
            self.machines.pop((e["site_uid"], e["design"]), None)
        elif k == "new_material":
            self.found[e["a"]] = e
        elif k == "knowhow_lost":
            self.lost[e["design"]] = step


_of = weakref.WeakKeyDictionary()         # Book -> Chronicle


def chronicle(book):
    c = _of.get(book)
    if c is None:
        c = _of[book] = Chronicle(book.seed, book.cfg)
        # a resumed or branched recording: catch up with its past, told and untold, in the order it happened
        notes = iter(book.notices)
        n = next(notes, None)
        for i in range(len(book.events) + 1):
            while n is not None and (n[0] <= i or i == len(book.events)):
                e = book._event(*n[1:7], bool(n[7]))
                book._place(e)
                c.learn(e)
                n = next(notes, None)
            if i < len(book.events):
                c.learn(book.events[i], book.events[i]["score"])
    return c


class Later:
    """Causes by event, not by number: events of the same season are told before they are numbered, and `Book` asks for
    the numbers only once they have them (or -1 if it left the event out)."""

    def __init__(self, events):
        self.events = events

    def __iter__(self):
        return (e["id"] for e in self.events)


def describe_event(e, book):
    """The hook of `history.Book`. `book` offers the names and facts known so far. If it has a `pop` table
    ({site uid: people}), the number of people touched counts towards the score, and events too small to tell are marked
    with `fold`: the book keeps count of them without giving them an entry."""
    c = chronicle(book)
    pop = getattr(book, "pop", None)
    causes = links.causes(e, c, book)
    title, text = words.tell(e, c, book, causes, pop)
    far = words.nearest(c, book, e["cell"], e["step"])[0] if e["site_uid"] < 0 and e["cell"] >= 0 else 0.
    score = float(f"{c.score(e, pop, far, book):.3g}")
    fold = book.teller is not None and c.small(e, book, pop, far)
    c.learn(e, None if fold else score)
    return {"title": title, "text": text, "score": score, "causes": Later(causes), "fold": fold}
