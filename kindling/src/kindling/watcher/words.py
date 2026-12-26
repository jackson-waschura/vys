"""One title and a few sentences per event, from recorded facts only. Numbers appear where the simulation's own formula
for `mag` can be turned back into them; where a kind of event covers two things that cannot be told apart, the words
stay general."""
import math
from ..core import config as K
from ..core.names import PROCESSES
from .links import eruption_size, god_kind

YEAR = K.STEPS_PER_YEAR
_ORD = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
_HIGH = ["curious", "bold", "greedy", "loyal", "patient", "harsh", "restless", "born teacher"]
_LOW = ["incurious", "timid", "generous", "fickle", "impatient", "gentle", "home-loving", "secretive"]
_UNITS = [("crushes", "t of grain or ore a week"), ("cuts", "t a week"), ("lifts", "thousand tonne-metres of water a week"),
          ("gives", "kW of warmth"), ("smelts", "t a week"), ("pulls with", "kW"), ("presses", "t a week"), ("spins", "t of fibre a week")]
_USEFUL = [5, 5, 1, 5, 1, 1, 1, .1]              # as history.Book judges what a machine is best at
_DO = dict(heat="heating", crush="crushing", mix="mixing", burn="burning", spin="spinning", press="pressing", ferment="fermenting")
_GOD = {"raise": "The ground is pushed up", "lower": "The ground sinks", "flood": "Water is poured over the land",
        "river": "A new channel is cut", "fault": "The crust is broken loose", "climate": "The planet's climate is changed",
        "drought": "The ground is dried out", "quake": "The crust is strained to breaking", "eruption": "A volcano is opened",
        "meteor": "A rock is sent from the sky", "plague": "Sickness is sent", "protect": "Land and people are mended",
        "strike": "Lightning is sent", "inspire": "Characters are bent", "move": "People are carried away",
        "gift": "A machine nobody made is left in a field", "ore": "The ore in the ground is changed"}


def _n(x):
    """A count as people say it."""
    x = max(float(x), 0)
    return f"{x:.0f}" if x < 20 else f"{5 * round(x / 5)}" if x < 200 else f"{10 * round(x / 10):,}"


def _share(m):
    """A fraction in words that promise no more than two digits."""
    m = min(max(m, 0.), 1.)
    for hi, s in ((.015, "one in a hundred"), (.035, "one in forty"), (.07, "one in twenty"), (.115, "one in ten"),
                  (.15, "one in eight"), (.225, "one in five"), (.29, "one in four"), (.4, "one in three"), (.58, "half")):
        if m < hi:
            return "about " + s
    return "about two in three" if m < .7 else "about three in four" if m < .82 else "nearly all" if m > .92 else "more than four in five"


def _years(steps):
    y = steps / YEAR
    return "a few weeks" if steps < 9 else f"{round(steps / 4.33)} months" if y < 1.5 else f"{round(y)} years"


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


def nearest(c, book, cell):
    """(km, uid) of the closest settlement alive at the last frame; (inf, -1) if there is none."""
    return min(((c.km(book.sites[u]["cell"], cell), u) for u in sorted(book.present) if u in book.sites), default=(math.inf, -1))


def _near(c, book, cell):
    """Where a cell is, told by the closest living settlement."""
    if cell < 0:
        return "in the wilds"
    km, u = nearest(c, book, cell)
    if not math.isfinite(km):
        return "in empty country"
    return f"at {book.site(u)}" if km < 15 else f"near {book.site(u)}" if km < 60 else f"{round(km, -1):.0f} km from {book.site(u)}"


def _standing(e, c, noun, record="worst"):
    """How it ranks in this planet's own past, as a sentence; '' when there is nothing to say."""
    k, past = e["kind"], c.mags[e["kind"]]
    if not past:
        return f"It is the first {noun} this planet has seen."
    if len(past) >= 3 and e["mag"] > past[-1]:
        return f"It is the {record} {noun} so far, out of {len(past) + 1}."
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


def _what(book, d):
    """(short name, what it does in a clause) of a design."""
    x = book.designs.get(d)
    if not x:
        return "a forgotten machine", ""
    best = [max(p[i] for p in x["effect"]) for i in range(8)]
    i = max(range(8), key=lambda i: best[i] / _USEFUL[i])
    does = f"it {_UNITS[i][0]} up to {best[i]:.2g} {_UNITS[i][1]}" if best[i] > 0 else ""
    return x["name"], does


def tell(e, c, book, causes, pop=None):
    k, step, m = e["kind"], e["step"], e["mag"]
    place, who = book.site(e["site_uid"]), book.person(e["uid"])
    here = pop.get(e["site_uid"]) if pop else None
    s = _KINDS[k](e, c, book, place, who, m, causes, here) if k in _KINDS else None
    if s is None:
        s = (k.replace("_", " "), f"{k.replace('_', ' ')} {_near(c, book, e['cell'])}.")
    title, *text = s
    if e.get("act") and k != "god_act":
        text.append("It came from outside, not from this planet.")
    cap = lambda t: t[:1].upper() + t[1:]
    return cap(title), " ".join([f"Year {step // YEAR + 1}.", *(cap(t) for t in text if t)])


# --- one function per kind: (e, chronicle, book, place, who, mag, causes, people living there or None) -> title, sentences...

def _first_people(e, c, b, at, who, m, causes, here):
    return f"First people at {at}", f"{_share(m)} of everyone alive begins at {at}."


def _site_founded(e, c, b, at, who, m, causes, here):
    n = "60 or more people" if m >= .995 else f"{_n(60 * m)} people"
    return f"{at} founded", f"{n} leave home and settle at {at}."


def _site_abandoned(e, c, b, at, who, m, causes, here):
    born = b.sites.get(e["site_uid"], {}).get("founded_step")
    old = f", {_years(e['step'] - born)} after it was founded" if born is not None else ""
    return f"{at} abandoned", f"Nobody lives at {at} any more{old}. At its largest it held {_n(60 * m / max(1 - m, .001))} people.", _after(causes, e, b)


def _invention(e, c, b, at, who, m, causes, here):
    name, does = _what(b, e["design"])
    up = b.designs.get(e["design"], {}).get("parent", [])
    age, t = _age(b, e["uid"], e["step"]), _temper(b, e["uid"])
    who_ = f"{who}{f', {age}' if age is not None else ''}{f', {t}' if t else ''},"
    grew = f"It grew out of {' and '.join(b.design(p) for p in up[:2])}." if up else "It was not made from any earlier machine."
    first = c.kinds["invention"].n + c.kinds["first_of_kind"].n == 0
    if e["kind"] == "first_of_kind":
        return f"A new kind of machine: {name}", f"At {at}, {who_} makes a machine unlike any before it{f': {does}' if does else ''}.", grew
    return f"{'The first machine: ' if first else ''}{name}", f"At {at}, {who_} works out a machine{f': {does}' if does else ''}.", grew


def _machine_built(e, c, b, at, who, m, causes, here):
    name, does = _what(b, e["design"])
    d = b.designs.get(e["design"])
    if c.local.get(("machine_built", ("design", e["design"]))) is None and d:
        gap = e["step"] - d["step"]
        when = f"{_years(gap)} after it was thought of" if gap > 3 else "as soon as it was thought of"
        return f"{name} goes to work", f"{at} is the first place to build it, {when}{f'; {does}' if does else ''}."
    return f"{at} builds {name}", f"{at} puts it to work{f'; {does}' if does else ''}."


def _machine_burst(e, c, b, at, who, m, causes, here):
    built = c.machines.get((e["site_uid"], e["design"]))
    age = f" The first one there was built {_years(e['step'] - built['step'])} earlier." if built else ""
    return f"{b.design(e['design'])} bursts at {at}", f"The machine fails violently and can hurt whoever stands near.{age}", _standing(e, c, "burst machine")


def _machine_worn_out(e, c, b, at, who, m, causes, here):
    lost = "Nobody at the place knew how to mend it." if m > .5 else ""
    return f"{b.design(e['design'])} wears out at {at}", f"The last one at {at} is worn out.", lost


def _knowhow_lost(e, c, b, at, who, m, causes, here):
    d = b.designs.get(e["design"])
    age = f" It had been known for {_years(e['step'] - d['step'])}." if d else ""
    last = f"{who} was the last who understood it." if e["uid"] >= 0 else "Nobody is left who understands it."
    return f"{b.design(e['design'])} is forgotten", f"{last}{age}"


def _deaths(noun, title, verb):
    def f(e, c, b, at, who, m, causes, here):
        size = f" By the end of the season {_n(here)} {'person lives' if here == 1 else 'people live'} there." if here else ""
        return f"{title} at {at}", f"{verb} {_share(m)} of {at} in the past half year.{size}", _standing(e, c, noun), _after(causes, e, b)
    return f


def _epidemic(e, c, b, at, who, m, causes, here):
    came = next((x for x in causes if x["kind"] == "epidemic"), None)
    via = f"{b.site(came['a'])}, which trades with {at}, had fallen ill {_years(e['step'] - came['step'])} earlier." if came else ""
    size = f" of {_n(here)} people" if here else ""
    return f"Sickness at {at}", f"Sickness takes hold in {at}{f', a place{size}' if size else ''}.", via, _standing(e, c, "epidemic"), _after(causes, e, b)


def _quake(e, c, b, at, who, m, causes, here):
    if e["a"] >= 0:
        how = "levels much of" if m > .5 else "cracks walls all over" if m > .2 else "rattles"
        return f"The earthquake hits {at}", f"The shaking {how} {at}."
    M = 5 + 4 * m
    near = _near(c, b, e["cell"])
    up = next((x for x in causes if x["kind"] == "god_act"), None)
    size = "magnitude 9 or more" if m >= .995 else f"magnitude {M:.1f}"
    past = c.mags["quake"]
    big = _standing(e, c, "earthquake", "strongest") if not past or m > past[-1] else ""
    return f"Earthquake {near}", f"The ground breaks {near}, {size}.", big, "The strain was put there from outside." if up else ""


def _eruption(e, c, b, at, who, m, causes, here):
    s, near = eruption_size(e), _near(c, b, e["cell"])
    haze = "Its ash dims the sun over the whole planet." if s > .4 else ""
    q = "The earthquake of the same week opened the way." if any(x["kind"] == "quake" for x in causes) else ""
    return f"Eruption {near}", f"A volcano opens {near}.", haze, q, _standing(e, c, "eruption", "largest")


def _nature(word, says, noun, record="worst"):
    def f(e, c, b, at, who, m, causes, here):
        near = _near(c, b, e["cell"])
        wave = "The earthquake under the sea sent the wave." if e["kind"] == "flood" and any(x["kind"] == "quake" for x in causes) else ""
        return f"{word} {near}", says.format(near=near), wave, _standing(e, c, noun, record), "" if wave else _after(causes, e, b)
    return f


def _leader_rises(e, c, b, at, who, m, causes, here):
    age, t = _age(b, e["uid"], e["step"]), _temper(b, e["uid"])
    old = next((x for x in causes if x["kind"] == "leader_dies"), None)
    n = _n(2 ** (12 * m) - 1)
    top = "No one on this planet has led so many." if c.mags["leader_rises"] and m > c.mags["leader_rises"][-1] + .002 else ""
    since = f"{b.person(old['a'])} had died {_years(e['step'] - old['step'])} before." if old else ""
    return (f"{who} rises at {at}", f"{who}{f', {age}' if age is not None else ''}{f', {t}' if t else ''}, "
            f"now stands above everyone they follow, with about {n} people behind them.", since, top)


def _leader_dies(e, c, b, at, who, m, causes, here):
    age = _age(b, e["uid"], e["step"])
    rose = b.rose.get(e["uid"])
    since = e["step"] - b.events[rose]["step"] if rose is not None and rose < len(b.events) else None
    struck = "Lightning sent from outside killed them." if any(x["kind"] == "god_act" for x in causes) else \
        "Raiders had come to the place that week." if any(x["kind"] == "raid" for x in causes) else _after(causes, e, b)
    led = f"They rose to lead {_years(since)} earlier." if since else ""
    weight = "More people followed them than live there now." if .75 < m else ""
    return f"{who} of {at} dies", f"{who}, a leader at {at}, dies{f' aged {age}' if age is not None else ''}.", led, weight, struck


def _split(e, c, b, at, who, m, causes, here):
    # `lead` writes a = the top they leave, b = the one who leaves
    old, new = b.person(e["a"]), b.person(e["b"])
    dead = next((x for x in causes if x["kind"] == "leader_dies"), None)
    won = next((x for x in causes if x["kind"] == "conquest"), None)
    t = _temper(b, e["b"])
    why = ""
    if dead:
        why = (f"{old} had just died." if dead["a"] == e["a"] else
               f"{b.person(dead['a'])}, whom {old} followed as leader, had died {_years(e['step'] - dead['step'])} before.")
    elif won:
        why = f"{old} had taken them by force {_years(e['step'] - won['step'])} before."
    return (f"{new} breaks with {old}", f"{new}{f', {t},' if t else ''} leaves {old} and takes {_share(m)} of that following along.", why,
            "It is the first time a people has split on this planet." if not c.mags["split"] else "")


def _merge(e, c, b, at, who, m, causes, here):
    top, new = b.person(e["a"]), b.person(e["b"])
    big = "The two followings were nearly as large." if m > .8 else ""
    return f"{new} follows {top}", f"{new} brings their own followers under {top}.", big


def _raid(e, c, b, at, who, m, causes, here):
    us, them = b.people(e["a"]), b.people(e["b"])
    near = _near(c, b, e["cell"])
    end = "They win, and carry off goods and people." if m > .5 else ""      # a lost raid never scores above .5
    kin = "The two had been one people until " + _years(e["step"] - causes[0]["step"]) + " earlier." if causes and causes[0]["kind"] == "split" else ""
    t = c.local.get(("raid", c.subject(e)))
    again = f"It is the {_ORD[t.n + 1]} raid between them." if t and t.n + 1 in _ORD else ""
    first = "It is the first raid this planet has seen." if not c.mags["raid"] else ""
    return f"{us} raid {them}", f"{b.person(e['a'])} sends fighters against {b.person(e['b'])}'s people {near}.", end, kin, again or first


def _conquest(e, c, b, at, who, m, causes, here):
    near = _near(c, b, e["cell"])
    return (f"{b.person(e['a'])} conquers {b.person(e['b'])}", f"Beaten {near}, {b.person(e['b'])}'s people must follow {b.person(e['a'])}.",
            f"The beaten place holds {_share(m)} of the two sides' people.", _standing(e, c, "conquest", "largest"))


def _mine_dry(e, c, b, at, who, m, causes, here):
    return f"{at} runs out of ore", f"An ore that {at} dug is spent.", "It was most of what they mined." if m > .6 else ""


def _trade(e, c, b, at, who, m, causes, here):
    x = b.site(e["b"])
    d = c.km(b.sites.get(e["a"], {}).get("cell", -1), b.sites.get(e["b"], {}).get("cell", -1))
    far = f", {round(d, -1):.0f} km apart" if math.isfinite(d) and d >= 5 else ""
    return f"{at} trades with {x}", f"Goods begin to move between {at} and {x}{far}.", "They are the first on this planet to trade." if not c.mags["trade_opened"] else ""


def _material(e, c, b, at, who, m, causes, here):
    x = next((y for y in reversed(b.mats) if y["slot"] == e["a"]), None)
    name = b.material(e["a"])
    if not x:
        return f"New material: {name}", f"{at} makes something new."
    a, z, p = x["src"]
    of = b.material(a) + (f" with {b.material(z)}" if z >= 0 else "") if a >= 0 else ""
    how = f" by {_DO.get(PROCESSES[p], 'working')} {of}" if of and 0 <= p < len(PROCESSES) else ""
    text = (x.get("text") or "").rstrip(".")
    return f"New material: {name}", f"{at} makes {name} for the first time{how}.", f"{text}." if text else ""


def _pop_record(e, c, b, at, who, m, causes, here):
    return f"{at} is the largest place yet", f"{at} reaches about {_n(300 * m / max(1 - m, .001))} people, more than any settlement before it."


def _collapse(e, c, b, at, who, m, causes, here):
    dead = next((x for x in causes if x["kind"] == "leader_dies"), None)
    gone = next((x for x in causes if x["kind"] == "split"), None)
    why = f"{b.person(dead['a'])} had just died." if dead else f"{b.person(gone['b'])} had just left with {_share(gone['mag'])} of the following." if gone else ""
    return f"Rule from {at} falls apart", f"Whoever leads {at} now has less than half the followers its leader had at the height.", why, \
        _after([x for x in causes if x is not dead], e, b), "No place had fallen so far before." if len(c.mags["collapse"]) >= 3 and m > c.mags["collapse"][-1] else ""


def _god_act(e, c, b, at, who, m, causes, here):
    k = god_kind(e)
    s = _GOD.get(k, "Something is changed")
    whom = f"It falls on {b.person(e['b'])}." if k in ("strike", "inspire", "move") and e["b"] >= 0 else ""
    where = f" {_near(c, b, e['cell'])}" if e["cell"] >= 0 else ""
    if e.get("_said"):                   # god.describe of the action itself, handed over by `Book`
        return f"A hand from outside: {s[0].lower() + s[1:]}", e["_said"], f"The place lies {_near(c, b, e['cell'])}." if e["cell"] >= 0 else "", whom
    return f"A hand from outside: {s[0].lower() + s[1:]}", f"{s}{where}. No cause on this planet explains it.", whom


_KINDS = dict(
    first_people=_first_people, site_founded=_site_founded, site_abandoned=_site_abandoned, invention=_invention, first_of_kind=_invention,
    machine_built=_machine_built, machine_burst=_machine_burst, machine_worn_out=_machine_worn_out, knowhow_lost=_knowhow_lost,
    famine=_deaths("famine", "Hunger", "Hunger has killed"), cold_deaths=_deaths("killing cold", "Killing cold", "Cold has killed"),
    epidemic=_epidemic, quake=_quake, eruption=_eruption,
    flood=_nature("Flood", "Water stands over the low ground {near}.", "flood"),
    drought=_nature("Drought", "A run of dry years sets in {near}; the fields have little water to spare.", "drought"),
    freeze=_nature("Hard frost", "A hard frost sets in {near}.", "hard frost"),
    fire=_nature("Wildfire", "Fire runs through the dry country {near}.", "wildfire", "largest"),
    meteor=_nature("Meteor strike", "A rock from the sky hits the ground {near}.", "meteor strike"),
    leader_rises=_leader_rises, leader_dies=_leader_dies, split=_split, merge=_merge, raid=_raid, conquest=_conquest, mine_dry=_mine_dry,
    trade_opened=_trade, new_material=_material, pop_record=_pop_record, collapse=_collapse, god_act=_god_act)
