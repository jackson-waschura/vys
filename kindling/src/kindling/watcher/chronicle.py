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

# How much a kind of event can matter to people at all. The one hand-made part of the ranking; everything else is counted.
STAKE = dict(first_people=1, site_founded=.65, site_abandoned=.8, invention=.85, first_of_kind=1, machine_built=.6,
             machine_burst=.75, machine_worn_out=.45, knowhow_lost=.9, famine=1, cold_deaths=.95, epidemic=.95, quake=.8,
             eruption=.95, flood=.75, drought=.75, freeze=.7, fire=.55, leader_rises=.65, leader_dies=.7, split=.8, merge=.7,
             raid=.85, conquest=1, mine_dry=.75, trade_opened=.6, new_material=.9, pop_record=.7, god_act=1, meteor=1,
             collapse=.8)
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
        self.recent = collections.defaultdict(lambda: collections.deque(maxlen=400))    # kind -> events, oldest first
        self.last_here = {}                                      # (kind, who or where) -> step
        self.partners = collections.defaultdict(set)             # site uid -> site uids it has traded with
        self.machines = {}                                       # (site uid, design) -> its machine_built, while it stands
        self.found = {}                                          # material slot -> its new_material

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

    # --- surprise -----------------------------------------------------------------------------------------------------
    def rarity(self, e):
        """1 for something this planet has never seen, towards 0 for its daily bread."""
        step, k, sub = e["step"], e["kind"], self.subject(e)
        total = self.all.at(step) + KINDS * HALF
        seen = self.kinds[k].at(step)
        if sub is not None and (k, sub) in self.local:
            seen += min(4 * self.local[k, sub].at(step), seen)      # the same again in the same place is staler still
        return min(max(math.log(total / (seen + HALF)) / math.log(total / HALF), 0.), 1.)

    def extremity(self, e):
        """1 for the largest of its kind so far, 0 for the smallest, on a log scale: the top tenth of many is not a
        record. With little past, `mag` itself decides."""
        m, past = min(max(e["mag"], 0.), 1.), self.mags[e["kind"]]
        lo, hi = bisect.bisect_left(past, e["mag"]), bisect.bisect_right(past, e["mag"])
        above = len(past) - .5 * (lo + hi)
        n = len(past) + 2
        return min(max(math.log((above + 1.5 * (1 - m) + .3) / n) / math.log(.3 / n), 0.), 1.)

    def reach(self, e, pop=None):
        """0..1, the share of the planet's people it touches on a log scale; .5 when nobody can say."""
        n = headcount(e)
        site = pop.get(e["site_uid"]) if pop else None
        total = sum(pop.values()) if pop else 0
        if n is None and site is not None:
            n = site * (min(max(e["mag"], 0.), 1.) if e["kind"] in _DEADLY else 1.)
        if n is None:
            return .5
        return min(math.log1p(max(n, 0.)) / math.log1p(max(total, 400., n)), 1.)

    def score(self, e, pop=None, far=0.):
        """far: km from the event to the nearest people."""
        s = .5 * self.rarity(e) + .3 * self.extremity(e) + .2 * self.reach(e, pop)
        dims_all = e["kind"] == "eruption" and links.eruption_size(e) >= .4 and math.isfinite(far)
        s *= 1 if dims_all else .4 + .6 / (1 + (max(far - 15, 0) / 60) ** 2)
        return max(STAKE.get(e["kind"], .7) * s, .7 if e["kind"] == "god_act" else 0.)

    # --- memory -------------------------------------------------------------------------------------------------------
    def learn(self, e):
        k, step, sub = e["kind"], e["step"], self.subject(e)
        self.all.add(step)
        self.kinds[k].add(step)
        if sub is not None:
            self.local[k, sub].add(step)
            self.last_here[k, sub] = step
        bisect.insort(self.mags[k], e["mag"])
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


_of = weakref.WeakKeyDictionary()         # Book -> Chronicle


def chronicle(book):
    c = _of.get(book)
    if c is None:
        c = _of[book] = Chronicle(book.seed, book.cfg)
        for e in book.events:             # a resumed or branched recording: catch up with its past
            c.learn(e)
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
    ({site uid: people}), the number of people touched counts towards the score."""
    c = chronicle(book)
    pop = getattr(book, "pop", None)
    causes = links.causes(e, c, book)
    title, text = words.tell(e, c, book, causes, pop)
    score = c.score(e, pop, words.nearest(c, book, e["cell"])[0] if e["site_uid"] < 0 and e["cell"] >= 0 else 0.)
    c.learn(e)
    return {"title": title, "text": text, "score": score, "causes": Later(causes)}


def rerank(run_dir, pops=True):
    """Tell and score a finished recording again. pops: use the head counts of its frames. Returns new event dicts with
    the same ids; writes nothing."""
    from ..core.config import Cfg
    from ..history import Recording, store
    from ..history.book import Book
    r = Recording(run_dir)
    b = Book(r.manifest["seed"], Cfg(**store.read_json(r.dir / "run.json")["cfg"]))
    b.cast, b.sites, b.designs, b.mats = r.cast, r.sites, r.designs, r.manifest["mats"]
    peoples, out, at = r.peoples, [], -1
    for old in sorted(r.events, key=lambda e: e["id"]):
        if old["frame"] != at:
            at = old["frame"]
            f = r.frame(min(at, len(r) - 1))
            b.present = {int(u) for u in f.site("uid")}
            if pops:
                b.pop = {int(u): int(n) for u, n in zip(f.site("uid"), f.site("pop"), strict=True)}
            b.peoples = {p: {**v, "roots": [x for x in v["roots"] if x[0] <= f.step]} for p, v in peoples.items() if v["founded_step"] <= f.step}
            last = {}
            for p, v in b.peoples.items():
                for s, t in v["roots"]:
                    if (s, p) >= last.get(t, (-1, -1)):
                        last[t] = (s, p)
            b.root2pid = {t: p for t, (_, p) in last.items()}
        e = {**old, "causes": []}
        d = describe_event(e, b)
        lineage = b._lineage(e)
        e.update(title=d["title"], text=d["text"], score=min(max(float(f"{d['score']:.3g}"), 0.), 1.),
                 causes=sorted({i for i in [*d["causes"], *lineage] if 0 <= i < e["id"]}))
        b.events.append(e)
        b._remember(e)
        out.append(e)
    return out
