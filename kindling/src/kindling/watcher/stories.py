"""Stories no single event tells: they show only when many seasons or many places are laid side by side.

Every rule here looks at what the frames, the tables and the events say and asks whether something unusual has held long
enough to be true. None of them feeds back into the world, and none knows what a planet "should" do.

A story has a key ("comeback:12") and is told once per key; `level` lets it be told again when it has grown a good deal.
Rules compare at most the last `LOOK` seasons, so a resumed recording needs to see only those again.
"""
import collections
import numpy as np
from ..core import config as K
from ..core.names import JOBS, P
from ..history.observe import SITE_FIELDS
from . import words
from .chronicle import chronicle
from .words import YEAR, _n, _share, _years, best, count, does, many, ordinal, stuff, weight

COL = {n: i for i, n in enumerate(SITE_FIELDS)}
MACH = [COL[f"d{i}"] for i in range(K.MACHINE_SLOTS)], [COL[f"n{i}"] for i in range(K.MACHINE_SLOTS)]
LINK = [COL[f"l{i}"] for i in range(K.LINKS)], [COL[f"t{i}"] for i in range(K.LINKS)]
USE = [COL[f"u{i}"] for i in range(K.MACHINE_SLOTS)]
PLACES, COPIES = [5, 12, 30, 75, 200, 500], [50, 250, 1000, 5000]
AT_ONCE = 2              # entries of this sort a season; the rest wait, and are told if they still hold


class Season:
    def __init__(self, f, step, rows):
        self.f, self.step, self.rows = f, step, rows
        self.at = {int(u): i for i, u in enumerate(rows[:, 0])} if len(rows) else {}
        self.wide = rows.shape[1] == len(SITE_FIELDS) and len(rows) > 0 and bool((rows[:, COL["led"]] >= 0).any())
        self.pop = {int(u): int(n) for u, n in rows[:, [0, 2]].tolist()} if len(rows) else {}
        self.total = sum(self.pop.values())
        self.most = int(rows[:, COL["led"]].max()) if self.wide else 0        # the largest following of the season
        # design -> {site uid: copies}
        self.mach = collections.defaultdict(dict)
        if len(rows):
            d, n = rows[:, MACH[0]], rows[:, MACH[1]]
            for i, k in zip(*np.nonzero((d >= 0) & (n > 0))):
                self.mach[int(d[i, k])][int(rows[i, 0])] = float(n[i, k])
        self.copies = {d: sum(x.values()) for d, x in self.mach.items()}

    def get(self, uid, name):
        i = self.at.get(uid)
        return float(self.rows[i, COL[name]]) if i is not None and COL[name] < self.rows.shape[1] else None


class Teller:
    LOOK = 20 * 4 + 1                                          # seasons

    def __init__(self):
        self.past = collections.deque(maxlen=self.LOOK)
        self.told = None                                       # key -> (level, step)

    def remember(self, f, step, rows):
        self.past.append(Season(f, step, np.array(rows)))

    def season(self, book, f, step, rows):
        """[story] after the events of a season have been published."""
        if self.told is None:
            self.told = {}
            for e in book.events:
                if "story" in e:
                    self._mark(e["key"], e["step"])
        self.remember(f, step, rows)
        c = chronicle(book)
        out = []
        for rule in _RULES:
            for x in rule(self, book, c, self.past[-1]) or ():
                key, _, level = x["key"].partition("#")
                x.setdefault("mag", .5)
                x["story"] = rule.__name__ if "story" not in x else x["story"]
                was = self.told.get(key)
                if was is not None and (not level or int(level) <= was[0]):
                    continue
                e = {"kind": x["kind"], "story": x["story"], "mag": x["mag"], "step": step, "site_uid": x.get("site", -1), "a": -1, "b": -1, "cell": -1,
                     "design": x.get("design", -1), "_touch": x.pop("touch", None)}
                x["score"] = float(f"{c.score(e, book.pop, 0., book):.3g}")
                x["_e"] = e
                x["title"], x["text"] = words.finish(step, *x.pop("say"))
                out.append(x)
        out.sort(key=lambda x: (-x["score"], x["key"]))
        out = out[:AT_ONCE]
        for x in out:
            self._mark(x["key"], step)
            c.learn({**x.pop("_e"), "mag": float(f"{x['mag']:.3g}")}, x["score"])
        return out

    def _mark(self, key, step):
        k, _, level = key.partition("#")
        self.told[k] = int(level or 0), step

    def anew(self, key, years):
        """The key for telling something again, but not within so many years."""
        level, step = self.told.get(key, (0, -10 ** 9))
        return f"{key}#{level + (self.past[-1].step - step >= years * YEAR)}"

    def last(self, n):
        """The last n seasons, oldest first; [] while there are fewer."""
        return list(self.past)[-n:] if len(self.past) >= n else []


def _level(x, steps):
    return sum(x >= s for s in steps)


def _of(book, uid):
    """'a place of the Savien'; '' if they have no name yet."""
    p = book.peoples.get(book.site2pid.get(uid))
    return p["name"] if p else ""


def _maker(book, d, step):
    """What became of the maker, if it is worth a word."""
    x = book.designs[d]
    died = book.cast.get(x["maker_uid"], {}).get("died_step")
    who = book.person(x["maker_uid"])
    return f"{who} did not live to see it." if died is not None and died < step and died - x["step"] < 40 * YEAR else ""


def _real(book, d):
    return d in book.designs and "effect" in book.designs[d]


# --- machines -----------------------------------------------------------------------------------------------------------

def spread(T, book, c, now):
    """A machine many places have come to use: one entry instead of one for every copy."""
    for d, where in sorted(now.mach.items()):
        n, k = now.copies[d], len(where)
        level = (_level(k, PLACES) if k >= .3 * len(now.pop) else 0) + _level(n, COPIES)
        if not level or not _real(book, d):
            continue
        x = book.designs[d]
        i, amount = best(x)
        top = max(now.copies.values()) <= n and len(now.copies) > 2
        share = n / max(sum(now.copies.values()), 1)
        lead = "No machine is more common" + (f": {_share(share)} of all that stand are of this kind." if share > .2 else ".") if top else ""
        half = [h for h in COPIES if n >= h]
        title = f"{x['name']} reaches its {ordinal(half[-1])} copy" if half and n < 1.3 * half[-1] else ""
        if not title or any(e.get("key", "").startswith(f"spread:{d}#") and e["title"] == _cap(title) for e in book.events):       # it can shrink and grow again
            title = f"{x['name']} stands in {many(k, 'place')}"
        yield dict(kind="machine_built", key=f"spread:{d}#{level}", mag=min(k / max(len(now.pop), 1), 1), design=d, uid=x["maker_uid"], site=x["site_uid"],
                   causes=[book.born_of.get(d, -1)], touch=sum(now.pop[u] for u in where),
                   say=(title, f"{_years(now.step - x['step'])} after {book.person(x['maker_uid'])} worked it out at {book.site(x['site_uid'])}, {_n(n)} copies of {x['name']} are at work in "
                        f"{count(k)} of the planet's {count(len(now.pop))} places.", f"Each {does(i, amount)}.", lead, "" if f"spread:{d}" in T.told else _maker(book, d, now.step)))


def overtaken(T, book, c, now):
    """The usual machine for a job gives way to another."""
    seasons = T.last(24)
    if not seasons:
        return

    def ruler(s):
        """effect -> (design, how many copies)"""
        out = {}
        for d, n in sorted(s.copies.items()):
            if _real(book, d):
                i = best(book.designs[d])[0]
                if n > out.get(i, (0, 0))[1]:
                    out[i] = d, n
        return out
    ends, starts = [ruler(s) for s in seasons[-6:]], [ruler(s) for s in seasons[:12:2]]
    for i, (d, n) in sorted(ends[-1].items()):
        if any(r.get(i, (0,))[0] != d for r in ends) or any(i not in r for r in starts) or len({r[i][0] for r in starts}) > 1:
            continue
        old, m = starts[0][i]
        if old == d or m < 4 or n < 6 or n < 1.5 * now.copies.get(old, 0):
            continue
        a, b = book.designs[d], book.designs[old]
        r = best(a)[1] / best(b)[1]
        why = f"The new one does {words.times(r)} the old one." if r >= 1.2 else f"The new one does less than the old one{', but needs ' if b['source'] == 'river' != a['source'] or words._mass(a) < .8 * words._mass(b) or a.get('crew', 0) < b.get('crew', 0) - .2 else ''}{'no river' if b['source'] == 'river' and a['source'] != 'river' else 'less to build' if words._mass(a) < .8 * words._mass(b) else 'less to run' if a.get('crew', 0) < b.get('crew', 0) - .2 else ''}." if r < .85 else \
            f"The new one does the same with {weight(words._mass(a) / 1000)} of machine instead of {weight(words._mass(b) / 1000)}." if words._mass(a) < .8 * words._mass(b) else ""
        yield dict(kind="machine_built", key=f"overtaken:{i}:{d}", mag=min(n / (n + 20), 1), design=d, uid=a["maker_uid"], site=a["site_uid"], causes=[book.born_of.get(d, -1), book.born_of.get(old, -1)],
                   touch=sum(now.pop[u] for u in now.mach[d]),
                   say=(f"{a['name']} replaces {b['name']}", f"For {words.JOB[i]}, {_n(n)} copies of {a['name']} now stand against {'none' if not now.copies.get(old, 0) else 'only one' if now.copies[old] < 1.5 else _n(now.copies[old])} of {b['name']}, the usual machine six years ago.", why,
                        f"The new one is a descendant of the old." if old in words._line(book, a) else ""))


def other_use(T, book, c, now):
    """A machine kept for something other than what it is best at."""
    seasons = T.last(8)
    if not seasons or not now.wide:
        return
    tally = collections.defaultdict(collections.Counter)       # design -> effect it serves -> (site) seasons
    where = collections.defaultdict(set)
    for s in seasons:
        if not s.wide:
            return
        for k in range(K.MACHINE_SLOTS):
            for u, d, n, use in s.rows[:, [0, MACH[0][k], MACH[1][k], USE[k]]].tolist():
                if d >= 0 and n > 0 and use >= 0:
                    tally[int(d)][int(use)] += 1
                    where[int(d), int(use)].add(int(u))
    for d, t in sorted(tally.items()):
        if not _real(book, d):
            continue
        i, amount = best(book.designs[d])
        use, n = max(t.items(), key=lambda z: (z[1], -z[0]))
        places = [u for u in where[d, use] if u in now.pop]
        if use == i or len(places) < 3 or n < .7 * sum(t.values()) or n < 4 * len(places):
            continue
        x = book.designs[d]
        side = words.tops(x)[use]
        if side <= 0 or words.HANDS[i] * amount < 1.25 * words.HANDS[use] * side:
            continue                                           # as good at both: only its name says otherwise
        runs = {u for (e, _), w in where.items() if e == d for u in w if u in now.pop}
        yield dict(kind="machine_built", key=f"other_use:{i}:{use}", mag=min(len(places) / max(len(now.pop), 1) + .2, 1), design=d, uid=x["maker_uid"], causes=[book.born_of.get(d, -1)],
                   site=max(places, key=lambda u: (now.pop[u], u)), touch=sum(now.pop[u] for u in places),
                   say=(f"Not for {words.JOB[i]}: {x['name']} is kept for {words.JOB[use]}", f"{x['name']} {does(i, amount)} and, on the side, {does(use, side).removeprefix('can ')}. "
                        f"In {f'all {count(len(places))}' if len(places) == len(runs) else f'{count(len(places))} of the {count(len(runs))}'} places that have run it in the last two years, the side work is what saves people the most time."))


def extinct(T, book, c, now):
    """A machine that was common stands nowhere any more. Somebody may set it up again one day, so this is never told as its end."""
    if len(T.past) < 16:
        return
    top = collections.Counter()
    for s in T.past:
        for d, n in s.copies.items():
            top[d] = max(top[d], n)
    for d, n in sorted(top.items()):
        if n < 6 or not _real(book, d) or any(s.copies.get(d, 0) > 0 for s in list(T.past)[-12:]):         # some are taken down one year and set up again the next
            continue
        x = book.designs[d]
        i, _ = best(x)
        heir = max(((m, e) for e, m in now.copies.items() if _real(book, e) and best(book.designs[e])[0] == i), default=None)
        then = f"{book.designs[heir[1]]['name']} does its work now." if heir else f"No other machine made for {words.JOB[i]} is at work."
        forgot = f"The last who understood it died in year {c.lost[d] // YEAR + 1}." if d in c.lost else ""
        yield dict(kind="machine_worn_out", key=f"extinct:{d}", mag=min(n / (n + 20), 1), design=d, uid=x["maker_uid"], site=x["site_uid"], causes=[book.born_of.get(d, -1)],
                   say=(f"Nobody runs {x['name']} any more", f"{count(int(n))} copies of {x['name']} once stood at the same time. For three years there have been none, {_years(now.step - x['step'])} after it was worked out.", forgot, then))


def inventor(T, book, c, now):
    """One person behind many different machines."""
    by = collections.defaultdict(list)
    for d in sorted(book.designs):
        x = book.designs[d]
        if x["step"] <= now.step and "effect" in x and x["maker_uid"] >= 0:
            by[x["maker_uid"]].append(x)
    for u, ds in sorted(by.items()):
        jobs = sorted({best(d)[0] for d in ds})
        level = _level(len(ds), [4, 7, 12, 20])
        if not level or len(jobs) < 2 or now.step - ds[-1]["step"] > K.STEPS_PER_SEASON:
            continue
        age = words._age(book, u, now.step)
        n = sum(now.copies.get(d["id"], 0) for d in ds)
        yield dict(kind="invention", key=f"inventor:{u}#{level}", mag=min(len(ds) / 10, 1), uid=u, site=ds[-1]["site_uid"], design=ds[-1]["id"],
                   causes=[book.born_of.get(d["id"], -1) for d in ds], say=(
                       f"{book.person(u)}'s {ordinal(len(ds))} machine", f"{book.person(u)} of {book.site(ds[-1]['site_uid'])}{f', now {age},' if age is not None else ''} has worked out {many(len(ds), 'machine')} "
                       f"in {_years(max(now.step - ds[0]['step'], 60))}: {_list(words._a(w) if k == 1 else many(k, w, w + ('es' if w.endswith('s') else 's')) for w, k in sorted(collections.Counter(d['what'] for d in ds).items()))}.", f"{_n(n)} copies of them stand today." if n >= 5 else ""))


def _list(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def cradle(T, book, c, now):
    """Most of a planet's inventions come from one small place."""
    ds = [x for x in book.designs.values() if x["step"] <= now.step and x["maker_uid"] >= 0]
    level = _level(len(ds), [25, 100, 400])
    if not level or not now.total:
        return
    u, n = max(collections.Counter(x["site_uid"] for x in ds).items(), key=lambda z: (z[1], -z[0]))
    share = now.pop.get(u, 0) / now.total
    if u in now.pop and n >= .45 * len(ds) and share <= .5 * n / len(ds):
        yield dict(kind="invention", key=f"cradle:{u}#{level}", mag=n / len(ds), site=u, touch=now.pop[u], say=(
            f"{book.site(u)}, where machines come from", f"{count(n)} of the {count(len(ds))} machines ever worked out come from {book.site(u)}, home today to {_share(share)} of the planet's people."))


def obituary(T, book, c, now):
    """The death of someone whose machine many places run, leader or not."""
    seen = set()
    for d, where in sorted(now.mach.items(), key=lambda z: (-len(z[1]), z[0])):
        x = book.designs.get(d)
        if not x or len(where) < 5 or x["maker_uid"] in seen:
            continue
        u = x["maker_uid"]
        seen.add(u)
        p = book.cast.get(u, {})
        died = p.get("died_step")
        if died is None or p.get("born_step") is None or not now.step - 13 < died <= now.step or any(e["uid"] == u and e["step"] == died for e in book.events[-40:]):
            continue
        yield dict(kind="leader_dies", key=f"obituary:{u}", mag=min(len(where) / max(len(now.pop), 1), 1), uid=u, site=p.get("site_uid", -1), design=d, causes=[book.born_of.get(d, -1)],
                   touch=sum(now.pop[s] for s in where), say=(f"{book.person(u)} dies, maker of the {words._owner(book, x['name'], u)}",
                   f"{book.person(u)} dies at {(died - p['born_step']) // YEAR}. {count(len(where)).capitalize()} places run the {x.get('what') or 'machine'} {book.person(u)} worked out {_years(died - x['step'])} before."))


def bursts(T, book, c, now):
    """The same machine bursts at one place again and again: one entry that grows, instead of one for every copy."""
    for d, u in sorted({(e["design"], e["site_uid"]) for e in c.recent["machine_burst"] if e["step"] > now.step - YEAR}):
        v = c.bursts(d, u, now.step)
        level = _level(len(v), [3, 8, 16, 32, 64])
        if not level or u not in now.pop:
            continue
        name, at, left = book.design(d), book.site(u), now.mach.get(d, {}).get(u, 0)
        yield dict(kind="machine_burst", key=f"bursts:{d}:{u}:{v[0]['step']}#{level}", mag=min(len(v) / 20, 1), design=d, site=u, touch=now.pop[u], causes=_entries(v), say=(
            f"{name} keeps bursting at {at}" if level == 1 else f"{name} bursts at {at} for the {ordinal(len(v))} time",
            f"Copies of {name} have burst at {at} {_times(len(v))} in {_years(max(v[-1]['step'] - v[0]['step'], 60))}.",
            f"{at} still has {many(round(left), 'copy', 'copies')}." if left >= .5 else f"{at} has none left today."))


def bursts_over(T, book, c, now):
    """How a row of bursts ended: ten years without one, or nobody left there."""
    if now.step % YEAR:
        return
    for key in sorted(k for k in T.told if k.startswith("bursts:") and k.replace("bursts", "bursts_over", 1) not in T.told):
        d, u, start = map(int, key.split(":")[1:])
        v = [e for e in c.recent["machine_burst"] if (e["design"], e["site_uid"]) == (d, u) and e["step"] >= start]
        v = c.bursts(d, u, next((a["step"] for a, b in zip(v, v[1:]) if b["step"] - a["step"] > 10 * YEAR), v[-1]["step"])) if v else []
        if not v or (u in now.pop and now.step - v[-1]["step"] <= 10 * YEAR):
            continue
        name, at, left = book.design(d), book.site(u), now.mach.get(d, {}).get(u, 0)
        yield dict(kind="machine_burst", key=key.replace("bursts", "bursts_over", 1), mag=min(len(v) / 20, 1), design=d, site=u, touch=now.pop.get(u), causes=_entries(v), say=(
            f"{name} no longer bursts at {at}", f"From year {v[0]['step'] // YEAR + 1} to year {v[-1]['step'] // YEAR + 1} copies of {name} burst at {at} {_times(len(v))}.",
            f"Nobody lives at {at} any more." if u not in now.pop else
            f"For ten years none has, though {many(round(left), 'copy', 'copies')} still stand{'s' if round(left) == 1 else ''} there." if left >= .5 else "None has for ten years, and none stands there today."))


def _entries(v):
    """Ids of the events of a row that have entries of their own."""
    return [e["id"] for e in v if e.get("id", -1) >= 0][:4]


def machine_town(T, book, c, now):
    """A small place with most of the planet's machine power."""
    seasons = T.last(8)
    if not seasons:
        return
    share = lambda s, u: (s.get(u, "power") or 0) / max(float(s.rows[:, COL["power"]].sum()), 1e-9) if len(s.rows) else 0
    for u in sorted(now.pop):
        p = now.pop[u] / max(now.total, 1)
        if (now.get(u, "power") or 0) >= 2 and len(now.pop) >= 6 and p < .2 and all(share(s, u) >= max(.4, 3 * p) for s in seasons):
            d = max((d for d, w in now.mach.items() if u in w), key=lambda d: (now.mach[d][u], -d), default=None)
            yield dict(kind="machine_built", key=f"machine_town:{u}", mag=share(now, u), site=u, touch=now.pop[u], design=-1 if d is None else d, say=(
                f"{book.site(u)} runs on machines", f"{_share(share(now, u))} of all machine power on the planet turns at {book.site(u)}, where {_share(p)} of the people live.",
                f"The machine it has most of is {book.design(d)}, with {many(int(now.mach[d][u]), 'copy', 'copies')}." if d is not None else ""))


# --- trade and work -------------------------------------------------------------------------------------------------------

def one_good(T, book, c, now):
    """A place that eats by selling, one thing or many."""
    seasons, fed_by_trade, fed_free = T.last(12), [], []
    lately = lambda u, *how: any(now.step - T.told.get(f"{h}:{u}", (0, -10 ** 9))[1] < 10 * YEAR for h in how)
    if not seasons or not now.wide:
        return
    for u in sorted(now.pop):
        if now.pop[u] < 12 or any(s.get(u, "food_in") is None for s in seasons):
            continue
        food, farm = np.mean([min(s.get(u, "food_in"), 1.5) for s in seasons]), np.mean([s.get(u, "farmers") for s in seasons])
        if food < .3 or sum(s.get(u, "food_in") > .1 for s in seasons) < 10:
            continue
        g, n = collections.Counter(int(s.get(u, "sells")) for s in seasons).most_common(1)[0]
        sole = n >= 9 and np.mean([s.get(u, "sole") for s in seasons if s.get(u, "sells") == g]) >= .5
        sold = np.mean([s.get(u, "sold") for s in seasons if int(s.get(u, "sells")) == g])
        back, came = np.mean([max(s.get(u, "sold"), 0) for s in seasons]), np.mean([max(s.get(u, "bought") or 0, 0) for s in seasons])
        meal = next((m["props"][P["food"]] for m in reversed(book.mats) if m["slot"] == g and "props" in m), 0)       # person-weeks in a kg
        sizes = [s.pop[u] for s in seasons]
        folk, grown = float(np.median(sizes)), now.pop[u] > 2 * min(sizes)         # who ate over those years, not who is there today
        if back < max(.002, .1 * came) or 0 < 1000 * back * meal < .25 * food * folk:        # no price for what comes in
            if food < .5:
                continue
            fed_free.append(u)
            if grown or sum(1 for k in T.told if k.startswith("kept:")) >= 2 or lately(u, "one_good", "traders"):
                continue
            yield dict(kind="trade_opened", story="kept", key=f"kept:{u}", mag=min(food, 1), site=u, touch=now.pop[u], say=(
                f"{book.site(u)} is fed by others", f"For three years {_share(food)} of what the {_n(folk)} or so people of {book.site(u)} eat has come from other places, and {'next to nothing' if back < .002 or g < 0 else f'only {weight(back)} a week'} went back."))
            continue
        if g < 0 or g in (2, 3) or sold < .002:
            continue
        eat = f"For three years {_share(food)} of what the {_n(folk)} or so people of {book.site(u)} eat has come from other places."
        less = f"Only {_share(farm)} of their working hours go into finding food." if farm < .4 else ""
        if sole:
            say = f"{book.site(u)} lives by selling {book.plain_stuff(g)}", eat, f"Most of what they send in return is {stuff(book, g)}, {weight(sold)} a week.", less
        else:
            say = f"{book.site(u)} lives by trade", eat, f"They pay with whatever sells, most often {stuff(book, g)}.", less
        if not sole:
            fed_by_trade.append(u)
            if sum(1 for k in T.told if k.startswith("traders:")) >= 2:
                continue                                       # one is a story, the third is a way of life: told below
        if (f"traders:{u}" if sole else f"one_good:{u}") in T.told or grown or lately(u, "kept"):
            continue                                           # what it pays with has changed, not how it lives
        yield dict(kind="trade_opened", story="one_good" if sole else "traders", key=f"{'one_good' if sole else 'traders'}:{u}", mag=min(food, 1), site=u, touch=now.pop[u], say=say)
    n, level = len(fed_free), _level(len(fed_free), [3, 8, 16, 40])
    if level:
        big = max(fed_free, key=lambda u: (now.pop[u], -u))
        yield dict(kind="trade_opened", story="kept", key=f"fed_free#{level}", mag=min(n / len(now.pop), 1), site=big, touch=sum(now.pop[u] for u in fed_free), say=(
            f"{count(n)} places are fed by others", f"In {count(n)} of {count(len(now.pop))} places half or more of all food has come from elsewhere for three years, and hardly anything went back. {book.site(big)} is the largest of them, with {_n(now.pop[big])} people."))
    n, level = len(fed_by_trade), _level(len(fed_by_trade), [4, 8, 16, 40])
    if level:
        big = max(fed_by_trade, key=lambda u: (now.pop[u], -u))
        yield dict(kind="trade_opened", story="traders", key=f"by_trade#{level}", mag=min(n / len(now.pop), 1), site=big, touch=sum(now.pop[u] for u in fed_by_trade), say=(
            f"{count(n)} places live by trade", f"In {count(n)} of {count(len(now.pop))} places three in ten or more of all food has come from elsewhere for three years, paid for with many kinds of goods. {book.site(big)} is the largest of them, with {_n(now.pop[big])} people."))


def ware(T, book, c, now):
    """A made material that has become what many places sell."""
    seasons = T.last(4)
    if not seasons or not now.wide:
        return
    sells = lambda s: collections.Counter(int(x) for x in s.rows[:, COL["sells"]] if x >= 0)
    for g, n in sorted(sells(now).items()):
        level = _level(n, [4, 12, 40])
        if g < K.N_RAW or not level or n < .15 * len(now.pop) or any(sells(s)[g] < .7 * n for s in seasons):
            continue
        e = c.found.get(g)
        first = f"{book.site(e['site_uid'])} first made it {_years(now.step - e['step'])} ago." if e else ""
        yield dict(kind="trade_opened", key=f"ware:{g}#{level}", mag=min(n / len(now.pop), 1), site=e["site_uid"] if e else -1, causes=[e["id"]] if e and "id" in e else [],
                   say=(f"{book.plain_stuff(g).capitalize()} becomes a trade" if level == 1 else f"{count(n)} places now sell {book.plain_stuff(g)}", f"{stuff(book, g)} is now the best-paid thing that {count(n)} of {count(len(now.pop))} places send out.", first))


def hub(T, book, c, now):
    """One place through which the planet's goods pass."""
    seasons = T.last(8)
    if not seasons or len(now.pop) < 8:
        return

    def load(s):
        """uid -> t/week in and out; and the total sent"""
        out = collections.Counter()
        for r in s.rows:
            for l, t in zip(r[LINK[0]], r[LINK[1]]):
                if l >= 0 and t > 0:
                    out[int(r[0])] += float(t)
                    out[int(l)] += float(t)
        return out, sum(out.values()) / 2
    ls = [load(s) for s in seasons]
    out, total = ls[-1]
    if total < .2:
        return
    u = max(sorted(out), key=lambda u: out[u])
    share = min(o[u] / max(t, 1e-9) for o, t in ls)
    if share >= .5 and u in now.pop and now.pop[u] < .4 * now.total:
        yield dict(kind="trade_opened", key=f"hub:{u}", mag=share, site=u, touch=now.total * share, say=(
            f"All roads lead to {book.site(u)}", f"For two years {_share(share)} of everything carried between places has passed in or out of {book.site(u)}, where {_share(now.pop[u] / now.total)} of the people live."))


def craft_town(T, book, c, now):
    """A place given over to one job that is not food."""
    seasons = T.last(8)
    if not seasons or not now.wide:
        return
    for u in sorted(now.pop):
        if now.pop[u] < 15 or any(s.get(u, "craft") is None for s in seasons):
            continue
        j = int(now.get(u, "craft"))
        share = np.mean([s.get(u, "craft_share") for s in seasons])
        usual = np.median([r[COL["craft_share"]] for r in now.rows])
        name = JOBS[j]
        if any(int(s.get(u, "craft")) != j for s in seasons) or share < {"work": .55, "invent": .25, "fight": .2, "build": .4}.get(name, .45) or share < 1.8 * usual:
            continue
        yield dict(kind="pop_record", key=f"craft_town:{u}:{name}", mag=min(share, 1), site=u, touch=now.pop[u], say=(
            f"{book.site(u)}, a town of {dict(mine='miners', wood='woodcutters', haul='carriers', build='builders', work='workshops', invent='tinkerers', fight='fighters').get(name, 'idlers')}",
            f"For two years {_share(share)} of all working hours at {book.site(u)} have gone into {words.TRADE.get(name, name)}. Most places put {_share(usual)} into their main trade."))


def hungry(T, book, c, now):
    """A place short of food for years that holds on."""
    seasons = T.last(16)
    for u in sorted(now.pop) if seasons else ():
        fed = [s.get(u, "fed") for s in seasons]
        if now.pop[u] < max(20, .03 * now.total) or None in fed or np.mean(fed) >= .8 or sum(x < .85 for x in fed) < 13 or now.pop[u] < .8 * seasons[0].pop[u]:
            continue
        yield dict(kind="famine", key=f"hungry:{u}", mag=min(1 - np.mean(fed), 1), site=u, touch=now.pop[u], say=(
            f"{book.site(u)} goes hungry for years, and stays", f"For four years the people of {book.site(u)} have had {_share(np.mean(fed))} of the food they need. {_n(now.pop[u])} of them are still there."))


def alone(T, book, c, now):
    """A place nobody trades with while everybody else does."""
    if len(T.past) < T.LOOK or now.step % YEAR:
        return
    def ties(s):
        a, b = np.nonzero((s.rows[:, LINK[0]] >= 0) & (s.rows[:, LINK[1]] > 0))
        return {*s.rows[a, 0].astype(int).tolist(), *s.rows[a, np.array(LINK[0])[b]].astype(int).tolist()}
    busy, trading = set().union(*(ties(s) for s in T.past)), len(ties(now))
    said = {int(u) for k in T.told if k.startswith("alone:") for u in k[6:].split(",")}
    us = sorted((u for u in now.pop if u not in busy | said and now.pop[u] >= 20 and u in T.past[0].pop), key=lambda u: (-now.pop[u], u))
    if us and trading >= .5 * len(now.pop) >= 4:
        who, one = _list([book.site(u) for u in us[:3]]), len(us) == 1
        yield dict(kind="pop_record", key=f"alone:{','.join(map(str, us))}", mag=.6, site=us[0], touch=sum(now.pop[u] for u in us), say=(
            f"{who} keep{'s' if one else ''} to {'itself' if one else 'themselves'}", f"{who} {'has' if one else 'have'} traded with nobody for 20 years, while {count(trading)} of {count(len(now.pop))} places do. "
            f"{_n(sum(now.pop[u] for u in us))} people live there."))


# --- places over time -----------------------------------------------------------------------------------------------------

def _harms(c, book, u, since, step):
    """The disasters told of a place in a stretch of time, latest first."""
    out = [e for k in ("famine", "cold_deaths", "epidemic", "raid", "quake", "eruption", "flood", "drought") for e in c.recent[k]
           if since <= e["step"] <= step and (e["a"] == u if k in ("famine", "cold_deaths", "epidemic") else (e["mag"] > .2 and k != "drought" or e["mag"] > .4) and
                                             c.km(book.sites[u]["cell"], e["cell"]) <= (30 if k in ("eruption", "drought") else 1 if k != "quake" or e["a"] == u else -1))]
    return sorted(out, key=lambda e: (-e["step"], -e["mag"]))


def downfall(T, book, c, now):
    """A place that was large has lost most of its people for a year, without being given up."""
    if len(T.past) < 16:
        return
    for u in sorted(now.pop):
        series = [(s.pop[u], s.step, s.total) for s in T.past if u in s.pop]
        top, when, total = max(series, key=lambda z: (z[0], -z[1]))
        n = now.pop[u]
        if top < max(40, .1 * total) or len(series) < 5 or any(x[0] > .5 * top for x in series[-4:]) or sum(x[0] >= .8 * top for x in series) < 4:
            continue
        harm = _harms(c, book, u, when, now.step)
        names = []
        for e in harm:
            w = words._NAMES[e["kind"]].removeprefix("the ")
            if w not in names:
                names.append(w)
        near = [x for x in c.recent["site_founded"] if when - YEAR <= x["step"] <= now.step and x["a"] in now.pop and c.km(book.sites[u]["cell"], x["cell"]) <= 60]
        big = max(near, key=lambda x: (now.pop[x["a"]], -x["a"]), default=None)
        went = f"{book.site(big['a'])}, founded in the same years {_n(c.km(book.sites[u]['cell'], big['cell']))} km away, has {_n(now.pop[big['a']])}." if big and now.pop[big["a"]] >= .3 * (top - n) else ""
        if not went and len(near) > 1 and sum(now.pop[x["a"]] for x in near) >= .3 * (top - n):
            went = f"{_cap(count(len(near)))} places founded within 60 km in those years have {_n(sum(now.pop[x['a']] for x in near))} people together."
        why = f"In between came {_list([words._a(w) if w not in ('hunger', 'sickness', 'killing cold', 'frost') else w for w in names[:3]])}." if names else "" if went else "No disaster on record explains it."
        yield dict(kind="collapse", key=T.anew(f"downfall:{u}", 40), mag=min(1 - n / top, 1), site=u, touch=top - n, causes=[e["id"] for e in harm[:3] if "id" in e], say=(
            f"{book.site(u)} loses {'most' if n < .35 * top else 'half'} of its people", f"{book.site(u)} had {_n(top)} people in year {when // YEAR + 1}{f', {_share(top / total)} of everyone alive' if top > .15 * total else ''}. Now it has {_n(n)}.", why, went))


def comeback(T, book, c, now):
    """A place that lost most of its people for years and is as large as ever again."""
    if len(T.past) < 16:
        return
    for u in sorted(now.pop):
        series = [(s.pop[u], s.step) for s in T.past if u in s.pop]
        low, when = min(series, key=lambda z: (z[0], -z[1]))
        before = max((x for x in series if x[1] < when), key=lambda z: (z[0], z[1]), default=(0, 0))
        n = now.pop[u]
        if before[0] < max(35, .06 * now.total) or n < before[0] or sum(x[0] <= .55 * before[0] and x[1] > before[1] for x in series) < 8:
            continue
        yield dict(kind="pop_record", key=T.anew(f"comeback:{u}", 40), mag=min(1 - low / before[0], 1), site=u, touch=n, causes=[e["id"] for e in book.events if e.get("key", "").startswith(f"downfall:{u}#")][-1:], say=(
            f"{book.site(u)} comes back", f"{book.site(u)} had {_n(before[0])} people in year {before[1] // YEAR + 1} and only {_n(low)} {f'in year {when // YEAR + 1}' if when // YEAR > before[1] // YEAR else 'before that year was out'}. Now it has {_n(n)}, more than in year {before[1] // YEAR + 1}." if n > 1.1 * before[0] else
            f"{book.site(u)} had {_n(before[0])} people in year {before[1] // YEAR + 1} and only {_n(low)} {f'in year {when // YEAR + 1}' if when // YEAR > before[1] // YEAR else 'before that year was out'}. Now it has {_n(n)} again."))


def eclipse(T, book, c, now):
    """The largest place, long unchallenged, is overtaken."""
    seasons = T.last(48)
    if not seasons or len(now.pop) < 3:
        return
    top = lambda s: max(sorted(s.pop), key=lambda u: s.pop[u]) if s.pop else -1
    new, old = top(now), top(seasons[0])
    held = sum(top(s) == old for s in seasons[:-4])
    if new == old or old < 0 or any(top(s) != new for s in seasons[-4:]) or held < 38 or now.pop[new] < 1.1 * now.pop.get(old, 0):
        return
    age = now.step - book.sites[new]["founded_step"]
    yield dict(kind="pop_record", key=f"eclipse:{new}", mag=min(now.pop[new] / max(now.total, 1) * 2, 1), site=new, touch=now.pop[new], say=(
        f"{book.site(new)} overtakes {book.site(old)}", f"{book.site(old)} had been the largest place for {'ten years or more' if held == len(seasons) - 4 else 'most of the last twelve years'}. Now {book.site(new)} has {_n(now.pop[new])} people and {book.site(old)} "
        f"{'has ' + _n(now.pop[old]) if old in now.pop else 'is empty'}.", f"{book.site(new)} is only {_years(age)} old." if age < 30 * YEAR else ""))


def moving(T, book, c, now):
    """Every ten years, the small foundings and endings in one entry."""
    ten = 10 * YEAR
    if now.step % ten or now.step < ten:
        return
    say = lambda k, a, b: [e for e in c.recent[k] if a < e["step"] <= b]
    new, gone = say("site_founded", now.step - ten, now.step), say("site_abandoned", now.step - ten, now.step)
    if len(new) + len(gone) < 6:
        return
    age = lambda e: e["step"] - book.sites.get(e["a"], {}).get("founded_step", 0)
    brief = sum(age(e) < YEAR for e in gone)                  # camps, given up within the year
    old = len(gone) - brief
    last = [e["a"] for e in new if e["a"] in now.pop]
    pairs = collections.Counter(_of(book, u) for u in last)
    pairs.pop("", None)
    who = pairs.most_common(1)
    big = max(last, key=lambda u: (now.pop[u], -u), default=None)
    before = len(say("site_founded", now.step - 2 * ten, now.step - ten))
    odd = "at least twice as many as in the ten years before" if before and len(new) >= 2 * before else "at most half as many as in the ten years before" if len(new) and before >= 2 * len(new) else ""
    if not odd and any(k.startswith("moving:") for k in T.told):
        return                                                 # much as before: no news
    head = f"Ten restless years: {many(len(new), 'new camp') if new else 'no new camp'}, {many(len(gone), 'place') if gone else 'none'} given up" if len(gone) > .6 * len(new) else f"Ten years of settling: {many(len(new), 'new camp')}"
    left = _list([x for x in (f"{many(brief, 'camp')} did not see out {'its' if brief == 1 else 'their'} first year" if brief else "", f"{many(old, 'older place')} {'was' if old == 1 else 'were'} given up" if old else "") if x] or ["no place was given up"])
    yield dict(kind="pop_record", key=f"moving:{now.step // ten}", mag=min((len(new) + len(gone)) / (2 * len(now.pop) + 1), 1), site=-1 if big is None else big, touch=sum(now.pop[u] for u in last), say=(
        head, f"In ten years people made {many(len(new), 'new camp') if new else 'no new camp'}{f', {odd}' if odd else ''}. {_cap(left)}. {'All' if len(last) == len(new) > 1 else _cap(count(len(last)) if last else 'none')} of the new ones {'is' if len(last) == 1 else 'are'} still lived in." if new else f"In ten years people made no new camp. {_cap(left)}.",
        f"{book.site(big)} grew the most, to {_n(now.pop[big])} people." if big is not None else "", f"{'Most' if who[0][1] > .5 * len(last) else 'More'} of them belong to {who[0][0]} today{'' if who[0][1] > .5 * len(last) else ' than to anyone else'}." if who and who[0][1] >= 3 else ""))


# --- who follows whom -------------------------------------------------------------------------------------------------------

def _tops(book, s):
    """[(leader uid, people below, levels, straight below, site uids)], largest first."""
    out = {}
    for r in s.rows:
        if r[4] >= 0:
            x = out.setdefault(int(r[4]), [int(r[COL["led"]]), int(r[COL["deep"]]), int(r[COL["direct"]]), []])
            x[3].append(int(r[0]))
    return sorted(((u, *x) for u, x in out.items()), key=lambda z: (-z[1], z[0]))


def _shapes(book, s):
    """leader -> (levels against the fewest that would do, share who answer straight to them), for followings of 30 or more."""
    # two followers each is the narrowest ladder that still branches: it needs log2(1 + followers) levels
    return {u: (d / np.log2(1 + led), direct / led, d, led) for u, led, d, direct, _ in _tops(book, s) if led >= max(30, .05 * s.total)} if s.wide else {}


def _shape(T, book, now, want):
    """Leaders whose following has kept, for two years, a shape hardly any other on this planet had in the last twenty."""
    seasons = T.last(8)
    if not seasons or not now.wide:
        return
    k, least = (0, .85) if want == "deep" else (1, .25)
    for s in T.past:
        if not hasattr(s, "shapes"):
            s.shapes = _shapes(book, s)
    for u, led, deep, direct, sites in _tops(book, now):
        mine = [s.shapes[u][k] for s in seasons if u in s.shapes]
        if len(mine) < len(seasons) or min(mine) < least:
            continue
        others = [x[k] for s in T.past for v, x in s.shapes.items() if v != u]
        if len(others) >= 60 and np.mean(mine) >= np.percentile(others, 96):
            yield u, led, deep, direct, sorted(x[2] for s in T.past for v, x in s.shapes.items() if v != u and led / 2 <= x[3] <= 2 * led)


def deep(T, book, c, now):
    """A long ladder of leaders over few people."""
    for u, led, d, direct, others in _shape(T, book, now, "deep") or ():
        usual = others[len(others) // 2] if len(others) >= 20 else d
        if d < usual + 2:
            continue
        yield dict(kind="leader_rises", key=f"deep#{d}", mag=min(d / 12, 1), uid=u, site=book.cast.get(u, {}).get("site_uid", -1), touch=led, say=(
            f"{book.person(u)} rules through {count(d)} ranks", f"Between {book.person(u)} and the lowest of {_n(led)} followers stand {many(d - 1, 'level')} of leaders. "
            f"Only {many(direct, 'person', 'people')} answer{'s' if direct == 1 else ''} to {book.person(u)} directly.", f"No other leader of about as many people {'in the last 20 years has' if len(T.past) == T.LOOK else 'has ever'} had so long a ladder." if d > others[-1] else f"Others with about as many followers mostly have {count(usual)}."))


def flat(T, book, c, now):
    """Many people who all follow one leader directly."""
    for u, led, d, direct, _ in _shape(T, book, now, "flat") or ():
        if direct < 15:
            continue
        yield dict(kind="leader_rises", key=f"flat:{u}", mag=min(direct / 60, 1), uid=u, site=book.cast.get(u, {}).get("site_uid", -1), touch=led, say=(
            f"{book.person(u)} leads {_n(direct)} people in person", f"Of {book.person(u)}'s {_n(led)} followers {_share(direct / led)} answer to nobody in between. Other leaders of the time have far fewer around them."))


def _cap(s):
    return s[:1].upper() + s[1:]


def house(T, book, c, now):
    """The lead of a people passed from parent to child again and again."""
    for p, v in sorted(book.peoples.items()):
        r = [x for x in v["roots"] if x[0] <= now.step]
        if len(r) < 3 or r[-1][0] < now.step - 13 or v["ended_step"] is not None:
            continue
        line = [r[-1][1]]
        for _, u in reversed(r[:-1]):
            if u in line:
                break
            if book.cast.get(line[-1], {}).get("mum", -2) != u:
                break
            line.append(u)
        if len(line) < 3:
            continue
        line.reverse()
        led = max((x[1] for x in _tops(book, now) if x[0] == line[-1]), default=0) if now.wide else None
        if led is not None and led < max(20, .05 * now.total):
            continue
        since = next(s for s, u in r if u == line[0])
        yield dict(kind="leader_rises", key=f"house:{p}#{len(line)}", mag=min(len(line) / 6, 1), uid=line[-1], site=book.cast.get(line[-1], {}).get("site_uid", -1), touch=led, say=(
            f"The {ordinal(len(line))} generation: the house of {book.person(line[0])}", f"{book.person(line[-1])} now leads {v['name']}, after {_list([f'{words._a(_kin(k))} ({book.person(u)})' for k, u in enumerate(reversed(line[:-1]))][:3])}.",
            f"The family has led them for {_years(now.step - since)}." if now.step - since > YEAR else ""))


def _kin(k):
    return ["parent", "grandparent", "great-grandparent"][k] if k < 3 else "forebear"


def _sizes(book, s):
    """people id -> how many live in the places it held, by the names of the time."""
    out = collections.Counter()
    top = {}
    for p, v in book.peoples.items():
        for st, u in v["roots"]:
            if st <= s.step and (st, p) >= top.get(u, (-1, -1)):
                top[u] = st, p
    for r in s.rows:
        if int(r[4]) in top:
            out[top[int(r[4])][1]] += int(r[2])
    return out


def _peoples(T, book, now):
    # by the year is enough, and counts must be taken with the tables of today
    return [(s, _sizes(book, s)) for s in list(T.past)[::-4][::-1]]


def people_rise(T, book, c, now):
    """One people comes to hold half of everybody."""
    if now.step % YEAR or len(T.past) < 24 or len(now.pop) < 5:
        return
    past = _peoples(T, book, now)
    for p, n in sorted(past[-1][1].items()):
        share = n / max(now.total, 1)
        if share < .5 or any(s[p] < .45 * x.total for x, s in past[-3:]) or min(s[p] / max(x.total, 1) for x, s in past) > .25:
            continue
        v = book.peoples[p]
        x, low = min(((x, s[p]) for x, s in past), key=lambda z: z[1] / max(z[0].total, 1))
        yield dict(kind="leader_rises", key=T.anew(f"people_rise:{p}", 40), mag=share, uid=v["roots"][-1][1], site=book.cast.get(v["roots"][-1][1], {}).get("site_uid", -1), touch=n, say=(
            f"{'Half of all' if share < .6 else 'Most'} people now belong to {v['name']}",
            f"{book.person(v['roots'][-1][1])} of {v['name']} leads places with {_n(n)} of the planet's {_n(now.total)} people. {f'{_years(now.step - x.step)} ago it was {_share(low / max(x.total, 1))}.' if low else f'{_years(now.step - v["founded_step"])} ago there was no such people.' if now.step - v["founded_step"] < 20 * YEAR else f'{_years(now.step - x.step)} ago they had hardly anyone.'}"))


def people_fall(T, book, c, now):
    """A people that held much of the planet has lost most of it."""
    if now.step % YEAR or len(T.past) < 12:
        return
    past = _peoples(T, book, now)
    for p in sorted({p for _, s in past for p in s}):
        shares = [(s[p] / max(x.total, 1), x.step, s[p]) for x, s in past]
        top = max(shares, key=lambda z: (z[0], -z[1]))
        n = past[-1][1][p]
        if top[0] < .35 or top[2] < 40 or not 0 < n or shares[-1][0] > .35 * top[0] or shares[-2][0] > .5 * top[0]:
            continue
        v = book.peoples[p]
        left = [e for e in c.recent["split"] if top[1] <= e["step"] and book.root2pid.get(e["a"]) == p and c.moved(book, e) > .1 * top[2]]
        gain = max(((s, q) for q, s in past[-1][1].items() if book.peoples[q].get("from") == p), default=None)
        heads = {u for _, u in v["roots"]}
        dead = next((e for e in reversed(c.recent["leader_dies"]) if e["a"] in heads and e["step"] >= top[1] - K.STEPS_PER_SEASON), None)
        why = f"{book.peoples[gain[1]]['name']}, who broke away from them, are {_n(gain[0])} today." if gain and gain[0] > n else ""
        if dead:
            why = f"{book.person(dead['a'])}, who led them, died in year {dead['step'] // YEAR + 1}. {_cap(why)}".strip()
        yield dict(kind="leader_dies", key=T.anew(f"people_fall:{p}", 40), mag=min(top[0], 1), uid=v["roots"][-1][1], site=book.cast.get(v["roots"][-1][1], {}).get("site_uid", -1), touch=top[2], causes=[e["id"] for e in left[-3:] if "id" in e], say=(
            f"{_cap(v['name'])} fall from power", f"In year {top[1] // YEAR + 1} {_share(top[0])} of everyone alive belonged to {v['name']}. Now it is {_share(shares[-1][0])}, {'one person' if round(n) == 1 else _n(n) + ' people'}.", _cap(why)))


def people_end(T, book, c, now):
    """A people with a long past is a people no more. While the one who led them last is alive they have only lost their
    independence: `Book` gives them their name back when that leader breaks free."""
    for p, v in sorted(book.peoples.items()):
        end = v["ended_step"]                                  # wait a year: a leader may join another and be back by spring
        if end is None or not YEAR <= now.step - end < YEAR + K.STEPS_PER_SEASON or end - v["founded_step"] < 40 * YEAR:
            continue
        past = _peoples(T, book, now)
        top = max((s[p] for _, s in past), default=0)
        if top < max(20, .05 * now.total):
            continue
        last = v["roots"][-1][1]
        joined = next((e for e in reversed(c.recent["merge"]) if e["b"] == last and end - YEAR < e["step"] <= end), None) or next((e for e in reversed(c.recent["conquest"]) if e["b"] == last and end - YEAR < e["step"] <= end), None)
        gone = book.cast.get(last, {}).get("died_step") is not None
        how = (f"{book.person(last)}, their last leader, joined {book.person(joined['a'])}." if joined["kind"] == "merge" else
               f"{book.person(joined['a'])} beat {book.person(last)}, their last leader." if c.fought(joined) else
               f"{book.person(last)}, their last leader, gave in to {book.person(joined['a'])} without a fight.") if joined else f"{book.person(last)} was their last leader." if gone else f"{book.person(last)}, who led them last, is still alive."
        # who holds now what they held in the last season that still knew them
        had = next((us for s in reversed(T.past) if s.step <= end and (us := [int(r[0]) for r in s.rows if int(r[4]) == last])), [])
        heirs = collections.Counter()
        for u in had:
            heirs[_of(book, u)] += now.pop.get(u, 0)
        name, k = max(sorted(heirs.items()), key=lambda z: z[1], default=("", 0))
        if name and k > .5 * sum(heirs.values()):
            how += f" Most who lived in their places now belong to {name}." if len(had) > 1 else f" {book.site(had[0])}, where they lived, now belongs to {name}."
        yield dict(kind="leader_dies", key=T.anew(f"people_end:{p}", 20), mag=min((end - v["founded_step"]) / (200 * YEAR), 1), uid=last, site=book.cast.get(last, {}).get("site_uid", -1), touch=top, causes=[joined["id"]] if joined and "id" in joined else [], say=(
            f"{_cap(v['name'])} are no more" if gone else f"{_cap(v['name'])} have no leader of their own any more", f"After {_years(end - v['founded_step'])} and {many(len({u for _, u in v['roots']}), 'leader')} "
            f"{f'the name of {v["name"]} died out in year {end // YEAR + 1}' if gone else f'{v["name"]} came to follow others in year {end // YEAR + 1}'}. Within the last 20 years they were up to {_n(top)} people.", how))


def restless(T, book, c, now):
    """Someone who changes sides again and again."""
    ten = now.step - 10 * YEAR
    n = collections.Counter(e["b"] for k in ("split", "merge") for e in c.recent[k] if e["step"] > ten)
    for u, k in sorted(n.items()):
        level = _level(k, [6, 12, 24])
        if not level or book.cast.get(u, {}).get("died_step") is not None:
            continue
        led = {e["a"] for q in ("split", "merge") for e in c.recent[q] if e["step"] > ten and e["b"] == u}
        t = words._temper(book, u)
        yield dict(kind="split", key=f"restless:{u}#{level}", mag=min(k / 20, 1), uid=u, site=book.cast.get(u, {}).get("site_uid", -1), touch=book.ranks.get(u, 1), say=(
            f"{book.person(u)} changes sides {_times(k)} in ten years", f"In ten years {book.person(u)}{f', {t},' if t else ''} has joined or left a leader {count(k)} times, {'always the same one' if len(led) == 1 else f'going between {count(len(led))}'}.",
            f"{_n(book.ranks[u])} people follow {book.person(u)} today." if book.ranks.get(u, 0) > 3 else ""))


def raiders(T, book, c, now):
    """A leader whose people raid one place after another. Raids on one or two places are told as feuds."""
    ten = now.step - 10 * YEAR
    raids = [e for e in c.recent["raid"] if e["step"] > ten]
    for u, k in sorted(collections.Counter(e["a"] for e in raids).items()):
        level = _level(k, [5, 20])
        if not level or raids[-1]["a"] != u:
            continue
        where = collections.Counter(c.place_at(book, e["cell"], e["step"]) for e in raids if e["a"] == u)
        where.pop(-1, None)
        if len(where) < 3:
            continue
        won = [e for e in c.recent["conquest"] if e["step"] > ten and e["a"] == u]       # a raid's own numbers do not tell who won
        by = [p for p, _ in sorted(where.items(), key=lambda z: (-z[1], z[0]))]
        yield dict(kind="leader_rises", key=f"raiders:{u}#{level}", mag=min(k / 15, 1), uid=u, site=book.cast.get(u, {}).get("site_uid", -1), causes=[e["id"] for e in raids if e["a"] == u and "id" in e][-4:], touch=book.ranks.get(u, 0), say=(
            f"The raids of {book.person(u)}'s people", f"Fighters who follow {book.person(u)} have gone raiding {_times(k)} in ten years, against {count(len(by))} places: {_list([book.site(p) for p in by[:3]])}{' most of all' if len(by) > 3 else ''}.",
            f"{_times(len(won)).capitalize()} a place had to give in and follow {book.person(u)}." if won else ""))


def _times(n):
    return {1: "once", 2: "twice"}.get(n) or f"{count(n)} times"


def _row(book, us, v, place):
    """What a row of raids on one place came to, in one sentence."""
    calm, took = sum(not x[1] for x in v), sum(x[2] for x in v)
    at = book.site(place)
    if took < 2:
        return "" if not took else f"Once {at} gave in to {us} without a fight." if calm else f"Once {at} was beaten and had to follow {us}."
    how = "" if not calm else f", {'always' if calm == took else _times(calm)} without a fight"
    return f"{at} had to follow {us} {_times(took)}{how}{',' if how else ''} and {'each time but the last' if v[-1][2] else 'each time'} it was free again before they next came."


def feud(T, book, c, now):
    """One people comes for the same place again and again: one entry that grows, instead of one for every raid."""
    last = {}
    for k in ("raid", "conquest"):
        for e in reversed(c.recent[k]):
            if e["step"] <= now.step - K.STEPS_PER_SEASON:
                break
            x = c.whose(book, e["a"], e["step"]), c.place_at(book, e["cell"], e["step"])
            if min(x) >= 0 and (x not in last or e["step"] > last[x]["step"]):
                last[x] = e
    for (p, place), e in sorted(last.items()):
        v = c.visits(book, e)
        level = _level(len(v), [3, 8, 20])
        if not level:
            continue
        us, at = book.peoples[p]["name"], book.site(place)
        yield dict(kind="raid", key=f"feud:{p}:{place}:{v[0][0]}#{level}", mag=min(len(v) / 20, 1), uid=e["a"], site=place, touch=now.pop.get(place), causes=_told(c, v, e["cell"]), say=(
            f"{_cap(us)} will not leave {at} alone" if level == 1 else f"{_cap(us)} come for {at} for the {ordinal(len(v))} time",
            f"In {_years(max(v[-1][0] - v[0][0], 60))} {us} have come for {at} {_times(len(v))}.", _row(book, us, v, place), words._sizes(c, book, e, place)))


def feud_over(T, book, c, now):
    """How a row of raids ended: ten years without one, or nobody left to raid."""
    if now.step % YEAR:
        return
    empty = {}
    for key in sorted(k for k in T.told if k.startswith("feud:") and k.replace("feud", "feud_over", 1) not in T.told):
        p, place, start = map(int, key.split(":")[1:])
        cell = book.sites[place]["cell"]
        came = [e for k in ("raid", "conquest") for e in c.recent[k] if e["cell"] == cell and e["step"] >= start and c.whose(book, e["a"], e["step"]) == p]
        e = max(came, key=lambda e: e["step"], default=None)
        if e is None or (place in now.pop and now.step - e["step"] < 10 * YEAR):
            continue
        v, us, at = c.visits(book, e), book.peoples[p]["name"], book.site(place)
        if not v or v[0][0] != start:
            continue
        end = book.sites[place]["ended_step"]
        if place not in now.pop:                               # one ending, however many peoples came for it
            empty.setdefault(place, []).append((-len(v), key, p, v, e, end))
            continue
        theirs = book.site2pid.get(place) == p
        folk, lone = words._folk(now.pop[place]), book.peoples[p]["ended_step"]
        others = any(x["cell"] == cell and x["step"] > now.step - 10 * YEAR for k in ("raid", "conquest") for x in c.recent[k])        # another people came
        quiet = f"For ten years {us} have not come again" + (f"; since year {lone // YEAR + 1} they have had no leader of their own." if lone is not None else f", but others have." if others else ".")
        title, now_ = (f"{at} stays with {us}", f"For ten years {'they have not had to fight for it' if others else 'there has been no more fighting'}, and {at} still follows them, with {folk}.") if theirs else \
            (f"{at} is left in peace" if not others else f"{us} leave {at} alone", f"{quiet} {at} has {folk}{f' and follows {_of(book, place)}' if _of(book, place) else ''} today.")
        yield dict(kind="raid", key=key.replace("feud", "feud_over", 1), mag=min(len(v) / 20, 1), site=place, touch=now.pop.get(place), causes=_told(c, v, cell), say=(
            title, f"From year {v[0][0] // YEAR + 1} to year {v[-1][0] // YEAR + 1} {us} came for {at} {_times(len(v))}.", _row(book, us, v, place), now_))
    for place, rows in sorted(empty.items()):
        rows.sort(key=lambda r: r[:2])
        n, key, p, v, e, end = rows[0]
        if any(k.startswith("feud_over:") and k.split(":")[2] == str(place) for k in T.told) and (end is None or now.step - end > YEAR):
            continue
        us, at = book.peoples[p]["name"], book.site(place)
        others = [f"{book.peoples[r[2]]['name']} {_times(-r[0])}" for r in rows[1:]]
        yield dict(kind="raid", key=key.replace("feud", "feud_over", 1), mag=min(-n / 20, 1), site=place, touch=None, causes=_told(c, v, book.sites[place]["cell"]), say=(
            f"{at} is empty; {us} came {_times(-n)}", f"From year {v[0][0] // YEAR + 1} to year {v[-1][0] // YEAR + 1} {us} came for {at} {_times(-n)}{f', and {_list(others)}' if others else ''}.", _row(book, us, v, place),
            f"Nobody has lived there since year {end // YEAR + 1}." if end is not None else ""))


def _told(c, v, cell):
    """Ids of the raids and conquests of a row that have entries of their own."""
    steps = {x[0] for x in v}
    return [e["id"] for k in ("raid", "conquest") for e in c.recent[k] if e["cell"] == cell and e["step"] in steps and "id" in e and e["id"] >= 0][:4]


_RULES = [spread, overtaken, other_use, extinct, bursts, bursts_over, inventor, cradle, obituary, machine_town, one_good, ware, hub, craft_town, hungry, alone, downfall,
          comeback, eclipse, moving, deep, flat, house, people_rise, people_fall, people_end, restless, raiders, feud, feud_over]
