"""One title and a few sentences per event, from recorded facts only. Numbers appear where the simulation's own formula
for `mag` can be turned back into them or a frame shows them; where a kind of event covers two things that cannot be told
apart, the words stay general. Say what happened, how large it was, and why it mattered if the record shows it."""
import math
from ..core import config as K
from ..core.names import EFFECTS, PROCESSES
from ..history.book import WORTH
from .links import OPEN_FIRE, eruption_size, god_kind

YEAR = K.STEPS_PER_YEAR
SMELT = EFFECTS.index("smelt")
_ORD = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
_COUNT = "no one two three four five six seven eight nine ten eleven twelve".split()
_HIGH = ["curious", "bold", "greedy", "loyal", "patient", "harsh", "restless", "born teacher"]
_LOW = ["incurious", "timid", "generous", "fickle", "impatient", "gentle", "home-loving", "secretive"]
HANDS = [20., 1.6, 2., .16, 2., 10., 10., 300.] # people whose week a unit of each effect saves: economy.needs.UNIT
JOB = ["grinding", "cutting", "raising water", "warming homes", "melting and firing", "pulling loads", "pressing", "spinning"]
DOER = ["grinder", "cutter", "water lifter", "heater", "furnace", "hauler", "press", "spinning machine"]
TRADE = {"mine": "digging ore", "wood": "felling trees", "haul": "carrying goods", "build": "building", "work": "workshops and machines",
         "invent": "trying out new machines", "fight": "fighting"}
_GOD = {"raise": "The ground is pushed up", "lower": "The ground sinks", "flood": "Water is poured over the land",
        "river": "A new channel is cut", "fault": "The crust is broken loose", "climate": "The planet's climate is changed",
        "drought": "The ground is dried out", "quake": "The crust is strained to breaking", "eruption": "A volcano is opened",
        "meteor": "A rock is sent from the sky", "plague": "Sickness is sent", "protect": "Land and people are mended",
        "strike": "Lightning is sent", "inspire": "Characters are bent", "move": "People are carried away",
        "gift": "A machine nobody made is left in a field", "ore": "The ore in the ground is changed"}


# --- numbers ----------------------------------------------------------------------------------------------------------

def _n(x):
    """A count as people say it."""
    x = max(float(x), 0)
    return f"{x:.0f}" if x < 20 else f"{5 * round(x / 5)}" if x < 200 else f"{10 * round(x / 10):,}"


def count(n):
    """'three', '14', '1,250'."""
    return _COUNT[n] if 0 <= n < len(_COUNT) else f"{n:,}"


def many(n, one, more=None):
    return f"{count(n)} {one if n == 1 else more or one + 's'}"


def ordinal(n):
    return _ORD.get(n) or f"{n}{'th' if 10 < n % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _two(x):
    """Two digits that mean something: 0.036, 5.4, 54, 1,400."""
    x = float(f"{x:.2g}")
    return f"{x:,.0f}" if x >= 10 else f"{x:g}"


def weight(t):
    """Tonnes in a unit one can picture."""
    return f"{_two(t)} t" if t >= .995 else f"{_two(1000 * t)} kg" if t >= .000995 else f"{_two(1e6 * t)} g"


def _folk(n):
    """'about' is left to the caller: '45 people', 'one person'."""
    return "one person" if round(n) == 1 else f"{_n(n)} people"


def _share(m):
    """A fraction in words that promise no more than two digits."""
    m = min(max(m, 0.), 1.)
    for hi, s in ((.015, "one in a hundred"), (.035, "one in forty"), (.07, "one in twenty"), (.115, "one in ten"),
                  (.145, "one in eight"), (.183, "one in six"), (.225, "one in five"), (.29, "one in four"), (.4, "one in three"), (.58, "half")):
        if m < hi:
            return "about " + s
    return "about two in three" if m < .7 else "about three in four" if m < .82 else "nearly all" if m > .92 else "more than four in five"


def _years(steps):
    y = steps / YEAR
    return "a few weeks" if steps < 9 else f"{round(steps / 4.33)} months" if y < 1.5 else f"{round(y)} years"


def times(r):
    """How many times as much, from a ratio of 1.2 up."""
    return "half as much again as" if 1.35 <= r < 1.75 else "a quarter more than" if r < 1.35 else "twice as much as" if r < 2.5 else \
        f"{count(round(r))} times as much as"


# --- people, places, stuff ----------------------------------------------------------------------------------------------

def _temper(book, uid):
    """The one or two traits that stand out, as an adjective phrase; '' when none does."""
    t = book.cast.get(uid, {}).get("temper") or []
    top = sorted(range(len(t)), key=lambda i: -abs(t[i]))[:2]
    w = [(_HIGH if t[i] > 0 else _LOW)[i] for i in top if abs(t[i]) > .45]
    return " and ".join(x for x in w if x != "born teacher")


def _age(book, uid, step):
    b = book.cast.get(uid, {}).get("born_step")
    return None if b is None else max(step - b, 0) // YEAR


def _a(s):
    return f"a{'n' if s[:1].lower() in 'aeiou' else ''} {s}"


def stuff(book, slot):
    """'yodemium, a fibre rotted out of wood': an invented name never stands alone."""
    m = next((m for m in reversed(book.mats) if m["slot"] == slot), None)
    if m is None or 0 <= slot < 4:
        return book.material(slot)
    made = book.made_from(m["src"]) if all(s < 0 or book.plain_stuff(s) != book.plain_stuff(slot) for s in m["src"][:2]) else ""      # never 'metal made from metal'
    return f"{m['name']} ({book.plain_stuff(slot)}{' ' + made if made else ''})"


def young(book, uid, step):
    """True for a camp: a place that has not stood for a year yet. Nobody can know then whether it will last."""
    s = book.sites.get(uid)
    return s is not None and step - s["founded_step"] < YEAR


def spot(book, uid, step):
    """A place by name: 'Avelmar', or 'the Avelmar camp' in its first year."""
    return f"the {book.site(uid)} camp" if young(book, uid, step) else book.site(uid)


def nearest(c, book, cell, step, but=-1):
    """(km, uid) of the closest settlement that stood in week `step`; (inf, -1) if there was none. Events are told at the end of
    their season, and by then others may have been founded and some given up."""
    return min(((c.km(s["cell"], cell), u) for u, s in sorted(book.sites.items()) if u != but and s["founded_step"] <= step
                and (u in book.present if s["ended_step"] is None else s["ended_step"] > step)), default=(math.inf, -1))


def _near(c, book, cell, step):
    """Where a cell is, told by the closest living settlement."""
    if cell < 0:
        return "in the wilds"
    km, u = nearest(c, book, cell, step)
    if not math.isfinite(km):
        return "in empty country"
    at = spot(book, u, step)
    return f"at {at}" if km < 15 else f"near {at}" if km < 60 else f"{round(km, -1):.0f} km from {at}"


def _same_quakes(e, c):
    """How strong the earlier ones were, for a quake; how badly places were hit, for the damage of one. The two are told as one kind."""
    return sorted(x["mag"] for x in c.recent["quake"] if (x["a"] >= 0) == (e["a"] >= 0))


def _standing(e, c, noun, record="worst", past=None):
    """How it ranks in this planet's own past, as a sentence; '' when there is nothing to say."""
    k, past = e["kind"], c.mags[e["kind"]] if past is None else past
    if not past:
        return f"It is the first {noun} on record."
    if len(past) >= 3 and e["mag"] > past[-1]:
        return f"It is the {record} of {count(len(past) + 1)} so far."
    sub = c.subject(e)
    t = c.local.get((k, sub))
    if t and sub[0] == "site" and t.n + 1 in _ORD:
        return f"It is the {_ORD[t.n + 1]} here, {_years(e['step'] - c.last_here[k, sub])} after the last."
    return ""


_NAMES = dict(famine="the hunger", cold_deaths="the killing cold", epidemic="the sickness", drought="the drought", freeze="the frost",
              flood="the flood", fire="the fire", raid="the raid", eruption="the eruption", quake="the earthquake")


def _after(causes, e, book):
    """'It follows the drought of 5 months before.' Only for links that `links.causes` has checked."""
    said = []
    for x in causes:
        if x["kind"] in _NAMES and x["kind"] != e["kind"]:
            gap = e["step"] - x["step"]
            when = "of the same week" if gap < 2 else f"of {_years(gap)} before"
            said.append(f"{_NAMES[x['kind']]} {when}")
    return f"It follows {' and '.join(said[:2])}." if said else ""


# --- machines -----------------------------------------------------------------------------------------------------------

def tops(d):
    """The most a design does of each effect. A charge no hotter than an open fire melts nothing (economy.needs.melting)."""
    top = [max(p[i] for p in d["effect"]) for i in range(8)]
    top[SMELT] = max((p[SMELT] for p, t in zip(d["effect"], d["temp"]) if t > OPEN_FIRE), default=0.)
    return top


def best(d):
    """(index of what a design is best at, its best amount)."""
    top = tops(d)
    i = max(range(8), key=lambda i: top[i] * WORTH[i])
    return i, top[i]


def saves(d):
    """People whose work a design does, at what it is best at."""
    i, x = best(d)
    return HANDS[i] * x


def does(i, x):
    """What x units of effect i are, in a clause. x is measured in the best water or wind there is, so it is a most."""
    return "can " + [f"grind up to {weight(x)} a week", f"cut up to {weight(x)} a week", f"raise up to {weight(1000 * x)} of water by a metre each week",
                     f"give up to {_two(x)} kW of warmth", f"melt up to {weight(x)} a week", f"pull with up to {_two(1000 * x) + ' watts' if x < 1 else _two(x) + ' kW'}",
                     f"press up to {weight(x)} a week", f"spin up to {weight(x)} of thread a week"][i]


def worth(i, x):
    """The work of so many people; '' when it is about one."""
    n = HANDS[i] * x
    return f"the work of {_n(n) if n >= 12.5 else count(round(n))} people" if n >= 1.75 else ""


def _minding(d):
    c = d.get("crew")
    if c is None:
        return ""
    return "it runs almost by itself" if c < .4 else "someone must look in now and then" if c < 1 else f"it takes {many(round(c + .01) if c < 1.4 else math.ceil(c - .3), 'person', 'people')} to run"


def _what(book, d):
    """(short name, what it does in a clause) of a design."""
    x = book.designs.get(d)
    if not x:
        return "a forgotten machine", ""
    i, amount = best(x)
    return x["name"], does(i, amount) if amount > 0 else ""


def relatives(book, d, step):
    """Designs made earlier that are best at the same thing, strongest first."""
    me = book.designs[d]
    i, _ = best(me)
    old = [x for x in book.designs.values() if x["id"] != d and (x["step"], x["id"]) < (me["step"], d) and "effect" in x and best(x)[0] == i and best(x)[1] > 0]
    return sorted(old, key=lambda x: (-best(x)[1], x["id"]))


def _parts(d):
    return sorted(p for p in d["part"] if p > 0)


def alike(a, b):
    """The same machine for all anyone would notice: same drive, same job, within a tenth of the same output, and hardly more or
    fewer parts."""
    (i, x), (j, y) = best(a), best(b)
    return i == j and a.get("source") == b.get("source") and x > 0 and abs(x - y) <= .1 * max(x, y) and abs(len(_parts(a)) - len(_parts(b))) <= 2


def _owner(book, name, maker):
    """'Eiphasone's river spinner' -> 'river spinner' where the maker has just been named."""
    me = book.person(maker) + "'s "
    return name[len(me):] if name.startswith(me) else name


def tell(e, c, book, causes, pop=None):
    k, step, m = e["kind"], e["step"], e["mag"]
    place, who = spot(book, e["site_uid"], step), book.person(e["uid"])
    here = pop.get(e["site_uid"]) if pop else None
    s = _KINDS[k](e, c, book, place, who, m, causes, here) if k in _KINDS else None
    if s is None:
        s = (k.replace("_", " "), f"{k.replace('_', ' ')} {_near(c, book, e['cell'], step)}.")
    title, *text = s
    if e.get("act") and k != "god_act":
        text.append("It came from outside, not from this planet.")
    return finish(step, title, *text)


def finish(step, title, *text):
    cap = lambda t: t[:1].upper() + t[1:].replace("nearly all of everyone", "nearly everyone")
    return cap(title), " ".join([f"Year {step // YEAR + 1}.", *(cap(t) for t in text if t)])


# --- one function per kind: (e, chronicle, book, place, who, mag, causes, people living there or None) -> title, sentences...

def _first_people(e, c, b, at, who, m, causes, here):
    all_ = [x["site_uid"] for x in b.waiting if x["kind"] == "first_people" and x["step"] == e["step"]] if b.teller else []
    if len(all_) > 1:                    # one beginning, not one entry for each place
        us = [b.site(u) for u in all_]
        n = sum(b.pop.get(u, 0) for u in all_)
        return "The first people", f"{f'{_n(n)} people' if n else 'People'} begin in {count(len(us))} camps: {', '.join(us[:-1])} and {us[-1]}."
    size = f"{_n(here)} people, {_share(m)} of everyone alive, begin" if here else f"{_share(m)} of everyone alive begins"
    return f"First people at {at}", f"{size} at {at}."


def _site_founded(e, c, b, at, who, m, causes, here):
    n, at = "60 or more people" if m >= .995 else many(round(60 * m), "person", "people") if 60 * m < 1.5 else f"{_n(60 * m)} people", b.site(e["site_uid"])
    make, home = "makes" if n == "one person" else "make", b.home_of(e["site_uid"])
    n = f"{n} {'from ' + b.site(home) if home is not None else 'leave home and' if make == 'make' else 'leaves home and'} {make} camp"
    rest = "Nobody stays behind." if home is not None and home not in b.present else ""
    km, u = nearest(c, b, e["cell"], e["step"], e["site_uid"])
    back = c.ruin(b, e)
    if back and e["step"] - back[0] >= 5 * YEAR:
        old = b.site(back[1])
        return f"A camp where {old} stood", f"{n} on the ground of {old}, empty for {_years(e['step'] - back[0])}. They call it {at}.", rest
    if math.isfinite(km) and km >= 60:
        return f"{at}, a camp far from everyone", f"{n} at {at}, {round(km, -1):.0f} km from {spot(b, u, e['step'])}, the nearest place with people.", rest
    return f"A new camp: {at}", f"{n} at {at}{f', {_n(km)} km from {spot(b, u, e["step"])}' if math.isfinite(km) and km >= 5 else ''}.", rest


def _gone_to(c, b, e):
    """'Most of its people made camp at Hono, 510 km away.', as far as the people the frames show can tell."""
    to = b.bound_for(e["site_uid"])
    if to is None or to == e["site_uid"]:
        return ""
    if to < 0:
        return "Most of its last people died there."
    km = c.km(b.sites.get(to, {}).get("cell", -1), e["cell"])
    late = b.sites.get(to, {}).get("founded_step", -YEAR) - e["step"]
    new = late >= -K.STEPS_PER_SEASON
    if late > 1:                                               # they were still on the road
        return f"Most of its last people made camp at {b.site(to)} {_years(late)} later{f', {_n(km)} km away' if math.isfinite(km) and km >= 5 else ''}."
    return f"Most of its last people {'have made camp at' if new else 'went to'} {b.site(to)}{f', {_n(km)} km away' if math.isfinite(km) and km >= 5 else ''}."


def _site_abandoned(e, c, b, at, who, m, causes, here):
    born = b.sites.get(e["site_uid"], {}).get("founded_step")
    top = _n(60 * m / max(1 - m, .001))
    to = b.bound_for(e["site_uid"])
    moved = b.site(to) if to is not None and to >= 0 and to != e["site_uid"] else ""
    if young(b, e["site_uid"], e["step"]):
        return f"The camp at {b.site(e['site_uid'])} is {f'given up for {moved}' if moved else 'over'}", f"Nobody is left at {at}, {_years(e['step'] - born)} after it was made. It held {top} at most.", _gone_to(c, b, e), _after(causes, e, b)
    old = f" The place was {_years(e['step'] - born)} old and once held {top}." if born is not None else f" It once held {top}."
    return f"{at} is given up for {moved}" if moved else f"{at} is empty", f"Nobody lives at {at} any more.{old}", _gone_to(c, b, e), _after(causes, e, b)


def _invention(e, c, b, at, who, m, causes, here):
    d = b.designs.get(e["design"])
    if not d or "effect" not in d:
        return f"A new machine by {who}", f"{who} of {at} works out a machine."
    name, what = d["name"], d.get("what") or "machine"
    i, amount = best(d)
    age, t = _age(b, e["uid"], e["step"]), _temper(b, e["uid"])
    who_ = f"{who}{f', {age}' if age is not None else ''}{f', {t}' if t else ''}, of {at}"
    w = worth(i, amount)
    good = f"It {does(i, amount)}{', ' + w if w else ''}{', and ' if w else '; '}{_minding(d)}." if amount > 0 and _minding(d) else f"It {does(i, amount)}." if amount > 0 else ""
    older = [x for x in b.designs.values() if x["id"] != d["id"] and (x["step"], x["id"]) < (d["step"], d["id"]) and "effect" in x]
    kin = relatives(b, d["id"], e["step"])
    up = [b.designs[p] for p in d.get("parent", []) if p in b.designs and "effect" in b.designs[p]]
    mine = lambda x: f"their own {_owner(b, x['name'], e['uid'])}" if x["maker_uid"] == e["uid"] else x["name"]
    # what became of it before: the same machine once known and then lost
    lost = forgotten(c, b, d)
    same = next((x for x in sorted(older, key=lambda x: x["step"]) if alike(x, d)), None)
    if lost:
        old = b.designs[lost[0]]
        return f"{who} finds {old['name']} again", f"{who_}, works out {_a(what)} that does what {old['name']} did before the last who understood it died, {_years(e['step'] - lost[1])} ago.", good
    if same and e["step"] - same["step"] >= 15 * YEAR and not any(p["id"] == same["id"] for p in up) and same["id"] not in _line(b, d):
        return f"{who} invents it again: {_a(what)}", f"{who_}, comes to {_a(what)} much like {same['name']} of {_years(e['step'] - same['step'])} before, and not by copying it.", good
    if up and up[0]["maker_uid"] == e["uid"] and same:
        return f"{who} reworks their {what}", f"{who_}, changes {_owner(b, up[0]['name'], e['uid'])} without making it much better.", good
    grew = ""
    other = [x for x in up if best(x)[0] != i and best(x)[1] > 0]
    if other:
        y, own = other[0], other[0]["maker_uid"] == e["uid"]
        src = f"their own {_owner(b, y['name'], e['uid'])}" if own else y["name"]
        grew = f"It began as {src}, a machine for {JOB[best(y)[0]]}."
        if len(up) > 1:
            z = next(x for x in up if x is not y)
            grew = f"It joins {src}, a machine for {JOB[best(y)[0]]}, with {mine(z)}."
    elif len(up) > 1:
        grew = f"It joins {mine(up[0])} with {mine(up[1])}."
    if not older:
        return f"The first machine: {name}", f"{who_}, makes the first machine anyone has had, {_a(what)}.", good
    if not kin:
        head = f"The first machine for {JOB[i]}"
        return f"{head}: {name}", f"{who_}, makes {_a(what)}. Nobody had made a machine for this before.", good, grew
    top = kin[0]
    r = amount / best(top)[1]
    if r >= 1.2:
        gap = e["step"] - top["step"]
        said = f"That is {times(r)} {mine(top)}, the best {f'of the last {_years(gap)}' if gap > 5 * YEAR else 'until now'}."
        return f"{who} builds the best {DOER[i]} yet" if r >= 1.5 else f"A better {what} by {who}", f"{who_}, makes {_a(what)}.", good, said, grew
    if not any(x.get("source") == d.get("source") for x in kin):
        by = {"river": "driven by a river", "wind": "driven by wind", "hand": "worked by hand", "fire": "driven by fire"}.get(d.get("source"))
        if by:
            return f"{who} makes the first {what}", f"{who_}, makes the first machine for {JOB[i]} that is {by}.", good, grew
    if grew:
        return f"{who} makes {_a(what)} out of {_a(other[0].get('what') or 'machine') if other else 'two others'}", f"{who_}, makes {_a(what)}.", good, grew
    light = next((x for x in up if _mass(x) > 1.6 * _mass(d) > 0 and best(x)[1] <= 1.15 * amount), None)
    if light:
        return f"{who} makes a lighter {what}", f"{who_}, gets as much out of {weight(_mass(d) / 1000)} of machine as {mine(light)} needs {weight(_mass(light) / 1000)} for.", good
    less = f"{top['name']} still does more." if best(top)[1] > 1.2 * amount else ""
    return f"{who} makes {_a(what)}", f"{who_}, works out {_a(what)}{f' from {mine(up[0])}' if up else ''}.", good, less


def forgotten(c, b, d):
    """(design, step its last knower died) of the machine d brings back; None if one like it was still understood, had been
    found again already, or still stands somewhere: people learn from a machine they can take apart."""
    like = [x for x in b.designs.values() if x["id"] != d["id"] and (x["step"], x["id"]) < (d["step"], d["id"]) and "effect" in x and alike(x, d)]
    return max(((x["id"], c.lost[x["id"]]) for x in like), key=lambda z: (z[1], z[0])) if like and all(
        x["id"] in c.lost and not b.copies.get(x["id"]) for x in like) else None


def routine(e, c, b):
    """True for a machine that adds nothing anyone would tell a neighbour: no new job, drive or record, not lost before,
    and little more than one its maker knew."""
    d = b.designs.get(e["design"])
    if not d or "effect" not in d:
        return False
    kin = relatives(b, d["id"], e["step"])
    if not kin or saves(d) <= 0 or not any(x.get("source") == d.get("source") for x in kin):
        return not kin and saves(d) <= 0
    if best(d)[1] >= 1.2 * best(kin[0])[1]:
        return False
    if forgotten(c, b, d):
        return False
    up = [b.designs[p] for p in d.get("parent", []) if p in b.designs and "effect" in b.designs[p]]
    if any(_mass(x) > 1.6 * _mass(d) > 0 and best(x)[0] == best(d)[0] and best(x)[1] <= 1.15 * best(d)[1] for x in up):
        return False
    if best(d)[1] < .4 * best(kin[0])[1]:
        return True                                            # far behind what others have
    if any("id" in x and e["step"] - x["step"] < 15 * YEAR and b.designs.get(x["design"], {}).get("what") == d["what"]
           for k in ("invention", "first_of_kind") for x in list(c.recent[k])[-60:]):
        return True                                            # one of these was news not long ago
    known = _line(b, d) | {x["id"] for x in kin if x["maker_uid"] == e["uid"]}
    twin = next((x for x in sorted(kin, key=lambda x: x["step"]) if alike(x, d)), None)
    if twin:                                                   # found twice, without copying and long after
        return twin["id"] in known or e["step"] - twin["step"] < 15 * YEAR
    return not any(best(x)[0] != best(d)[0] and saves(x) > 0 for x in up)


def _mass(d):
    return sum(d.get("mass", {}).values())


def _line(b, d):
    """Every design it descends from, as far back as is recorded."""
    out, now = set(), list(d.get("parent", []))
    while now:
        p = now.pop()
        if p not in out and p in b.designs:
            out.add(p)
            now += b.designs[p].get("parent", [])
    return out


def _machine_built(e, c, b, at, who, m, causes, here):
    name, what = _what(b, e["design"])
    d = b.designs.get(e["design"])
    if c.local.get(("machine_built", ("design", e["design"]))) is None and d:
        gap = e["step"] - d["step"]
        if gap >= 5 * YEAR:
            died = b.cast.get(d["maker_uid"], {}).get("died_step")
            gone = f"{b.person(d['maker_uid'])}, who thought of it, had been dead for {_years(e['step'] - died)}." if died is not None and died < e["step"] - YEAR else ""
            return f"{name} is built at last", f"{at} builds {name}, {_years(gap)} after it was thought of{f'. It {what}' if what else ''}.", gone
        if not c.mags["machine_built"]:
            return f"The first machine goes to work at {at}", f"{at} sets up {name}{f'. It {what}' if what else ''}."
        return f"{name} goes to work", f"{at} is the first place to build {name}, {_years(gap)} after it was thought of{f'. It {what}' if what else ''}."
    return f"{at} builds {name}", f"{at} puts {name} to work{f'. It {what}' if what else ''}."


def _machine_burst(e, c, b, at, who, m, causes, here):
    built = c.machines.get((e["site_uid"], e["design"]))
    again = built and any(x["design"] == e["design"] and x["site_uid"] == e["site_uid"] and x["step"] < built["step"] for x in c.recent["machine_built"])
    age = f"{at} had {'set the kind up again' if again else 'first set the kind up'} {_years(e['step'] - built['step'])} before." if built else ""
    # `mag` is its weight and crew, not the harm it did: no ranking from that
    return f"{b.design(e['design'])} bursts at {at}", f"A copy of {b.design(e['design'])} flies apart at {at}; whoever stands near can be hurt.", age, \
        "" if c.mags["machine_burst"] else "It is the first burst machine on record."


def _machine_worn_out(e, c, b, at, who, m, causes, here):
    lost = "Nobody there knew how to mend it." if m > .5 else ""
    return f"{at} loses {b.design(e['design'])}", f"The last copy of {b.design(e['design'])} at {at} wears out.", lost


def _knowhow_lost(e, c, b, at, who, m, causes, here):
    d = b.designs.get(e["design"])
    name = b.design(e["design"])
    before = c.lost.get(e["design"])         # learned again since, from one that still stood
    age = f"It had been lost once before, {_years(e['step'] - before)} ago, and learned again." if before is not None and e["step"] - before > YEAR else \
        f"It had been known for {_years(e['step'] - d['step'])}." if d else ""
    last = f"{who} was the last who understood {'their own ' + _owner(b, name, e['uid']) if d and d['maker_uid'] == e['uid'] else name}." if e["uid"] >= 0 else f"Nobody is left who understands {name}."
    left = b.copies.get(e["design"], 0)
    mend = f"Nobody can mend the {'only one' if left < 2 else count(int(left)) if left < 20 else _n(left)} still standing." if left else "No copy of it stands any more."
    return f"{name} is forgotten", last, age, mend


def _deaths(noun, title, verb):
    def f(e, c, b, at, who, m, causes, here):
        size = f" {_n(here)} {'person is' if here == 1 else 'people are'} left." if here else ""
        return f"{title} at {at}", f"{verb} {_share(m)} of {at} within half a year.{size}", _standing(e, c, noun), _after(causes, e, b)
    return f


def _epidemic(e, c, b, at, who, m, causes, here):
    came = next((x for x in causes if x["kind"] == "epidemic"), None)
    via = f"{spot(b, came['a'], e['step'])}, which trades with {at}, had fallen ill {_years(e['step'] - came['step'])} earlier." if came else ""
    size = f", home to {_folk(here)}" if here else ""
    was = next((x for x in reversed(c.recent["epidemic"]) if x["a"] == e["a"]), None)
    if was and e["step"] - was["step"] < YEAR / 2:             # one illness that ebbed for a while
        return f"Sickness flares up again at {at}", f"The sickness that took hold {_years(e['step'] - was['step'])} before flares up again at {at}{size}.", via
    return f"Sickness at {at}", f"Sickness takes hold at {at}{size}.", via, _standing(e, c, "epidemic"), _after(causes, e, b)


def _quake(e, c, b, at, who, m, causes, here):
    if e["a"] >= 0:
        how = "levels much of" if m > .5 else "cracks walls all over" if m > .2 else "rattles"
        size = f", home to {_folk(here)}" if here and m > .2 else ""
        src = next((x for x in causes if x["kind"] == "quake" and x["a"] < 0), None)
        far = c.km(src["cell"], e["cell"]) if src else 0.
        force = f"An earthquake of magnitude {5 + 4 * src['mag']:.1f}, {f'{_n(far)} km away' if far >= 5 else 'right beneath it'}, {how} {at}{size}." if src else f"The shaking {how} {at}{size}."
        return f"The earthquake hits {at}", force, _standing(e, c, "earthquake damage", past=_same_quakes(e, c)) if m > .2 and c.local.get(("quake", c.subject(e))) else ""
    M = 5 + 4 * m
    near = _near(c, b, e["cell"], e["step"])
    up = next((x for x in causes if x["kind"] == "god_act"), None)
    size = "magnitude 9 or more" if m >= .995 else f"magnitude {M:.1f}"
    past = _same_quakes(e, c)
    big = _standing(e, c, "earthquake", "strongest", past) if not past or m > past[-1] else ""
    return f"Earthquake {near}", f"The ground breaks {near}, {size}.", big, "The strain was put there from outside." if up else ""


def _eruption(e, c, b, at, who, m, causes, here):
    s, near = eruption_size(e), _near(c, b, e["cell"], e["step"])
    haze = "Its ash dims the sun over the whole planet." if s > .4 else ""
    q = "The earthquake of the same week opened the way." if any(x["kind"] == "quake" for x in causes) else ""
    return f"Eruption {near}", f"A volcano opens {near}.", haze, q, _standing(e, c, "eruption", "largest")


def _nature(word, says, noun, record="worst"):
    def f(e, c, b, at, who, m, causes, here):
        near = _near(c, b, e["cell"], e["step"])
        if e["kind"] == "drought":                             # told again only because the fields were short of water again
            was = next((x for x in reversed(c.recent["drought"]) if c.km(x["cell"], e["cell"]) < 60), None)
            if was and e["step"] - was["step"] < 3 * YEAR:
                return f"The drought {near} is not over", f"The fields {near} are short of water again, {_years(e['step'] - was['step'])} after the last time.", _standing(e, c, noun, record)
        wave = "An earthquake under the sea sent the wave." if e["kind"] == "flood" and any(x["kind"] == "quake" for x in causes) else ""
        return f"{word} {near}", says.format(near=near), wave, _standing(e, c, noun, record), "" if wave else _after(causes, e, b)
    return f


def _of_all(n, total):
    return f", {_share(n / total)} of everyone alive" if total and n >= .1 * total else ""


def _leader_rises(e, c, b, at, who, m, causes, here):
    age, t = _age(b, e["uid"], e["step"]), _temper(b, e["uid"])
    old = next((x for x in causes if x["kind"] == "leader_dies"), None)
    took = next((x for x in causes if x["kind"] in ("conquest", "merge")), None)
    n = 2 ** (12 * m) - 1
    # news of a rise comes in steps, so earlier news cannot tell who led the most: the seasons can
    past = [s for s in b.teller.past if s.wide] if b.teller else []
    top = ("No one has led so many before." if len(past) < b.teller.LOOK else "No one has led so many in the last 20 years.") \
        if len(past) >= 20 and len(past) == len(b.teller.past) and n > 1.05 * max(s.most for s in past) else ""
    mum = b.cast.get(e["uid"], {}).get("mum", -1)
    since = (f"{who} is the child of {b.person(old['a'])}, who led before and died {_years(e['step'] - old['step'])} earlier." if old and mum == old["a"] else
             f"{b.person(old['a'])}, who led before, had died {_years(e['step'] - old['step'])} earlier.") if old else \
        f"{b.person(took['b'])} had brought in new followers." if took and took["kind"] == "merge" else _taken(took, c, b) if took else ""
    return (f"{who} now leads {_n(n)} people", f"{who}{f', {age}' if age is not None else ''}{f', {t}' if t else ''}, of {at}, has {_n(n)} followers{_of_all(n, sum(b.pop.values()))}, "
            f"and follows nobody.", since, top)


def _leader_dies(e, c, b, at, who, m, causes, here):
    age = _age(b, e["uid"], e["step"])
    # someone who grows is told as risen again, so count from the first time
    first = next((x["step"] for x in c.recent["leader_rises"] if x["a"] == e["a"]), None)
    since = None if first is None else e["step"] - first
    struck = "Lightning sent from outside killed them." if any(x["kind"] == "god_act" for x in causes) else \
        "Raiders had come to the place that week." if any(x["kind"] == "raid" for x in causes) else _after(causes, e, b)
    n = c.led(b, e)
    share = _of_all(n, sum(b.pop.values()))
    led = f"{_n(n)} people{share}{',' if share else ''} lose their leader" if n > 1 else ""
    long = f"{who} first came to lead {_years(since)} before." if since and since > YEAR else ""
    made = [d["name"] for d in b.designs.values() if d.get("maker_uid") == e["uid"] and d["step"] <= e["step"]]
    things = [_owner(b, x, e["uid"]) for x in made]
    mine = [d["id"] for d in b.designs.values() if d.get("maker_uid") == e["uid"] and d["step"] <= e["step"]]
    left = int(sum(b.copies.get(i, 0) for i in mine))
    maker = f"{who} had worked out {_a(things[0]) if len(things) == 1 else many(len(things), 'machine')}; {'one still stands' if left == 1 else f'{_n(left)} copies stand today'}." if made and left else \
        f"{who} had worked out {_a(things[0]) if len(things) == 1 else many(len(things), 'machine')}, but nobody runs {'one' if len(things) == 1 else 'them'} today." if made else ""
    return f"{who} dies{f', maker of the {things[0]}' if left >= 5 and len(things) == 1 else ''}", f"{who} of {at} dies{f' at {age}' if age is not None else ''}{f'. {led}' if led else ''}.", long, maker, struck


def _split(e, c, b, at, who, m, causes, here):
    # `lead` writes a = the top they leave, b = the one who leaves
    old, new = b.person(e["a"]), b.person(e["b"])
    dead = next((x for x in causes if x["kind"] == "leader_dies"), None)
    won = next((x for x in causes if x["kind"] == "conquest"), None)
    t = _temper(b, e["b"])
    kin = b.cast.get(e["b"], {}).get("mum", -1) == e["a"] or b.cast.get(e["a"], {}).get("mum", -1) == e["b"]
    why = ""
    if dead:
        why = (f"{old} had just died." if dead["a"] == e["a"] else
               f"{b.person(dead['a'])}, who led before {old}, had died {_years(e['step'] - dead['step'])} earlier.")
    elif won:
        why = f"{old} had taken them by force {_years(e['step'] - won['step'])} before." if c.fought(won) else f"They had given in to {old} without a fight {_years(e['step'] - won['step'])} before."
    n = c.moved(b, e)
    size = (f"about {_n(n)} people" if n > 1.5 else "nobody else") + (f", {_share(m)} of all who followed {old}" if m < .92 else f", nearly all who followed {old}") if n else f"{_share(m)} of those who followed {old}"
    return (f"{new} breaks with {old}" if not dead or dead["a"] != e["a"] else f"{new} will not follow {old}'s heir", f"{new}{f', {t},' if t else ''} leaves and takes {size}.",
            f"{old} is {new}'s parent." if b.cast.get(e["b"], {}).get("mum", -1) == e["a"] else f"{old} is {new}'s child." if kin else "", why,
            "It is the first time a people has split." if not c.mags["split"] else "")


def _merge(e, c, b, at, who, m, causes, here):
    top, new = b.person(e["a"]), b.person(e["b"])
    n = c.moved(b, e)
    big = f"Until now {top} led hardly more than that." if m > .45 else ""
    again = c.again(e)
    return f"{new} joins {top}", f"{new}{f' and about {_n(n)} people' if n and n > 1 else ' and their followers'} now follow {top}.", big, again


def _taken(x, c, b):
    """How a conquest `x` of a few weeks ago brought a leader new followers."""
    at = b.site(c.place_at(b, x["cell"], x["step"]))
    return f"{at} had been taken by force." if c.fought(x) else f"{at} had given in without a fight."


def _sizes(c, b, e, place):
    """The two sides in numbers, as far as the last count of people tells them."""
    seat = b.cast.get(e["a"], {}).get("site_uid", -1)
    us, them = b.pop.get(seat), b.pop.get(place)
    return f"{b.site(place)} has {_folk(them)}; {b.site(seat)}, where {b.person(e['a'])} lives, has {_n(us) if us > 1 else 'one'}." if us and them and seat != place else ""


def _before(c, b, e):
    """'It is the third time in 12 years that they have come for Avelmar.'"""
    v = [x for x in c.visits(b, e) if x[0] < e["step"]]
    return f"It is the {ordinal(len(v) + 1)} time in {_years(e['step'] - v[0][0])} that they have come for this place." if v else ""


def _raid(e, c, b, at, who, m, causes, here):
    # e.a and e.b are the tops of the two sides. Which of a leader's places sent the fighters is not recorded, nor who won
    us, them, place = b.people(e["a"]), b.people(e["b"]), c.place_at(b, e["cell"], e["step"])
    if place < 0:
        there, title = _near(c, b, e["cell"], e["step"]), f"{us} raid {them}"
        what = f"Fighters who follow {b.person(e['a'])} attack {b.person(e['b'])}'s people {there}."
    else:
        there, title = spot(b, place, e["step"]), f"{us} raid {spot(b, place, e['step'])}"
        lives = b.cast.get(e["b"], {}).get("site_uid", -1) == place
        what = f"Fighters who follow {b.person(e['a'])} attack {there}, {'home of' if lives else 'which follows'} {b.person(e['b'])}."
    # mag = half of (dead against a tenth of both places), and .3 more if the raid was won. In a small raid three dead can
    # stand for a victory, so there it is left open. (59 raids on three planets: every one from .3 up was won, none below.)
    both = b.pop.get(b.cast.get(e["a"], {}).get("site_uid", -1), 0) + b.pop.get(place, 0)
    end = "They are beaten off." if m < .3 else f"At least {_share(.2 * (m - .3)).removeprefix('about ')} of all who live in the two places die." if m >= .55 else ""
    if m >= .3 and both >= 60:
        end = f"They win, and carry off goods. {end}".strip()
    kin = f"{b.person(e['a'])} and {b.person(e['b'])} had been on one side until " + _years(e["step"] - causes[0]["step"]) + " earlier." if causes and causes[0]["kind"] == "split" else ""
    first = "It is the first raid on record." if not c.mags["raid"] else ""
    return title, what, end, _sizes(c, b, e, place), kin, _before(c, b, e) or first


def _conquest(e, c, b, at, who, m, causes, here):
    """A place changes hands. A week with a conquest and no raid is one whose leader saw no hope and gave in."""
    A, B, place = b.person(e["a"]), b.person(e["b"]), c.place_at(b, e["cell"], e["step"])
    name = b.site(place) if place >= 0 else "a place " + _near(c, b, e["cell"], e["step"])
    top = place >= 0 and b.cast.get(e["b"], {}).get("site_uid", -1) == place       # else only a village of theirs
    more = _sizes(c, b, e, place), _before(c, b, e) or ("It is the first time on record that one people takes a place from another." if not c.mags["conquest"] else "")
    if c.fought(e):
        return (f"{A} conquers {B}", f"{B} is beaten at {name} and must follow {A}.", *more) if top else \
            (f"{b.people(e['a'])} conquer {name}", f"{name}, which followed {B}, is beaten and must follow {A}.", *more)
    if sum(x["step"] == e["step"] for x in b.waiting) >= K.EVENTS_PER_STEP:                # so full a week that the raid may be missing
        return f"{name} goes over to {A}", f"{name}, which followed {B}, now follows {A}.", *more
    if top:
        return f"{B} gave in to {A} without a fight", f"{B} of {name} saw no hope against {A}'s fighters and now follows {A}.", *more
    return f"{name} gave in to {A} without a fight", f"{name}, which followed {B}, saw no hope against {A}'s fighters and now follows {A}.", *more


def _mine_dry(e, c, b, at, who, m, causes, here):
    return f"{at} runs out of ore", f"An ore that {at} dug is spent.", "It was most of what they mined." if m > .6 else ""


def _trade(e, c, b, at, who, m, causes, here):
    x = spot(b, e["b"], e["step"])
    d = c.km(b.sites.get(e["a"], {}).get("cell", -1), b.sites.get(e["b"], {}).get("cell", -1))
    far = f", {_n(d)} km apart" if math.isfinite(d) and d >= 5 else ""
    foe = c.foes(b, e)
    was = next((y for y in c.recent["trade_opened"] if {y["a"], y["b"]} == {e["a"], e["b"]}), None)
    before = f"Such a trade between them first opened in year {was['step'] // YEAR + 1}." if was else ""
    # the event tells of a week's load after a time with next to nothing. A trickle of a few kilos may have gone on for years
    return f"{at} and {x} open a trade route{' again' if was else ''}", f"In one week 20 kg of goods or more go between {at} and {x}{far}. Lately hardly anything did.", before, \
        f"Their peoples had fought {_years(e['step'] - foe['step'])} before." if foe else ""


_BY = dict(heat="baking", crush="grinding", mix="stirring together", burn="burning", spin="spinning", press="pressing", ferment="rotting")


def _material(e, c, b, at, who, m, causes, here):
    x = next((y for y in reversed(b.mats) if y["slot"] == e["a"]), None)
    name = b.material(e["a"])
    if not x:
        return f"New material: {name}", f"{at} makes something new."
    a, z, p = x["src"]
    if a >= 0 and b.plain_stuff(a) == b.plain_stuff(e["a"]):
        return f"{name}: {b.plain_stuff(a)}, worked further", f"{at} makes {name} by {_BY[PROCESSES[p]]} {b.material(a)}{f' with {b.plain_stuff(z)}' if z >= 0 else ''}. It is still {b.plain_stuff(a)}."
    text = (x.get("text") or "").rstrip(".")
    plain = b.plain_stuff(e["a"])
    how = f" by {_BY[PROCESSES[p]]} {b.plain_stuff(a)}{f' with {b.plain_stuff(z)}' if z >= 0 else ''}" if a >= 0 and 0 <= p < len(PROCESSES) else ""
    old = next((y for y in b.mats if y["slot"] != e["a"] and y.get("found_step", 0) < e["step"] and b.plain_stuff(y["slot"]) == plain), None)
    like = f"It is another way to get {plain}; {old['name']} is much the same." if old and old["slot"] >= 16 else f"It is much like {old['name']}, which the ground gives." if old and old["slot"] >= 4 else \
        f"Until now {plain} came only from fields, woods and herds." if old else ""
    tail = text.split(" that ", 1)[1] if " that " in text else ""
    src = b.plain_stuff(a) + (f" and {b.plain_stuff(z)}" if z >= 0 else "")
    kind = plain if plain.endswith(("fibre", "cord", "coal", "ash", "wire", "powder", "clay", "timber", "dust", "glass", "meal", "grain", "drink", "meat", "cooked food", "metal", "pulp", "cloth")) else _a(plain)
    return f"{name}: {plain}{f' from {src}' if a >= 0 and b.plain_stuff(a) != plain else ''}", f"{at} makes {kind}{how}.", f"It {tail}." if tail else "", like, f"People call it {name}."


def _pop_record(e, c, b, at, who, m, causes, here):
    return f"{at} is the largest place yet", f"{at} grows to about {_n(300 * m / max(1 - m, .001))} people, more than any place before it."


def _collapse(e, c, b, at, who, m, causes, here):
    dead = next((x for x in causes if x["kind"] == "leader_dies"), None)
    gone = next((x for x in causes if x["kind"] == "split"), None)
    why = f"{b.person(dead['a'])} had just died." if dead else f"{b.person(gone['b'])} had just left with {_share(gone['mag'])} of the following." if gone else ""
    # mag = lost share * height / (height + 40), and more than .55 of the height is lost
    low = 40 * m / max(1 - m, .02)
    # it is counted by place: the leader may have lost them, or died, or only moved elsewhere and kept every one
    return f"No great leader lives at {at} any more", f"Whoever led from {at} once had {_n(low)} followers or more. Nobody who lives there now leads half as many.", why, \
        _after([x for x in causes if x is not dead], e, b)


def _god_act(e, c, b, at, who, m, causes, here):
    k = god_kind(e)
    s = _GOD.get(k, "Something is changed")
    whom = f"It falls on {b.person(e['b'])}." if k in ("strike", "inspire", "move") and e["b"] >= 0 else ""
    where = f" {_near(c, b, e['cell'], e['step'])}" if e["cell"] >= 0 else ""
    if e.get("_said"):                   # god.describe of the action itself, handed over by `Book`
        return f"A hand from outside: {s[0].lower() + s[1:]}", e["_said"], f"The place lies {_near(c, b, e['cell'], e['step'])}." if e["cell"] >= 0 else "", whom
    return f"A hand from outside: {s[0].lower() + s[1:]}", f"{s}{where}. No cause on this planet explains it.", whom


_KINDS = dict(
    first_people=_first_people, site_founded=_site_founded, site_abandoned=_site_abandoned, invention=_invention, first_of_kind=_invention,
    machine_built=_machine_built, machine_burst=_machine_burst, machine_worn_out=_machine_worn_out, knowhow_lost=_knowhow_lost,
    famine=_deaths("famine", "Hunger", "Hunger kills"), cold_deaths=_deaths("killing cold", "Killing cold", "Cold kills"),
    epidemic=_epidemic, quake=_quake, eruption=_eruption,
    flood=_nature("Flood", "Water stands over the low ground {near}.", "flood"),
    drought=_nature("Drought", "A run of dry years sets in {near}; the fields are short of water.", "drought"),
    freeze=_nature("Hard frost", "A hard frost sets in {near}.", "hard frost"),
    fire=_nature("Wildfire", "Fire runs through the dry country {near}.", "wildfire", "largest"),
    meteor=_nature("Meteor strike", "A rock from the sky hits the ground {near}.", "meteor strike"),
    leader_rises=_leader_rises, leader_dies=_leader_dies, split=_split, merge=_merge, raid=_raid, conquest=_conquest, mine_dry=_mine_dry,
    trade_opened=_trade, new_material=_material, pop_record=_pop_record, collapse=_collapse, god_act=_god_act)
