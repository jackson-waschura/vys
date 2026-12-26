"""What the reruns showed, in a few plain sentences. Pure text, no simulation."""
from .odds import SURE
from .words import _n

CLEAR = ("needed", "held_back", "changed", "sooner")


def _years(n):
    return "a year" if n == 1 else f"{n} years"


def _people(n):
    return "nobody" if n < .5 else "one person" if n < 1.5 else f"about {_n(n)} people"


def _cap(s):
    return s[:1].upper() + s[1:]


def _low(s):
    return s[:1].lower() + s[1:]


def _of(k, n):
    return f"all {n}" if k == n else f"none of {n}" if k == 0 else f"{k} of {n}"


def _alike(a, b):
    """Close enough to be called about the same number of people."""
    return abs(a - b) <= max(3, .25 * max(a, b))


def tell(d, who=""):
    """(headline, text, verdict) for one tested change, from the numbers `ask._ask` returns.

    verdict, on top of odds.judge: "changed" when it may well have happened anyway but the place went another way without it,
    "sooner" when the change itself brought the event on before its time, "thread" when losing other people undid it too."""
    n, far, k0, k1 = d["reruns"], d["reruns_far"], d["same"], d["with_same"]
    if_not, place, v = d["change"], d["place"], d["verdict"]
    he = who or "it"
    without = f"without {who}" if d["kind"] == "person" else f"where {who} lived" if d["kind"] == "spared" else "with that change"
    other = {"person": f"where somebody else {d.get('whence') or 'from the same place'} was lost instead", "spared": f"where {who} died as before"}.get(
        d["kind"], "where nothing was changed")
    a, b = d["people"], d["with_people"]
    grew = d["p_people"] < SURE and abs(a - b) >= max(3, .1 * max(a, b))
    later = _years(d["years"])
    away, missed = n - k0, n - k1
    within = f"within {'a year' if d['window'] >= 52 else 'three months'} of that time"
    if v == "sooner":
        counts = f"In {_of(d['early'], n)} reruns {without} the same thing came months earlier; {other}, that was so in {_of(d['with_early'], n)}."
    else:
        counts = f"In {_of(away, n)} reruns {without} {d['never']} {within}; {other}, that was so in {_of(missed, n)}."
        if d["early"]:
            counts += f" In {d['early']} of those {away} it had come months earlier instead."
    if d["fresh_trials"] and v == "needed":
        k, m = d["fresh"], d["fresh_trials"]
        luck = f"with nobody lost but other luck in the months before, it came in {_of(k, m)} reruns."
        counts += (" It took luck as well: " if 2 * k < m else " It did not take much luck: ") + luck
    rows = []
    if grew:
        gap = abs(a - b)
        if min(a, b) < .5 and a < b:
            head = f"{if_not}, {place} would probably have been empty {later} later, instead of holding {_people(b)}."
        else:
            head = f"{if_not}, {place} would have had about {_n(gap)} {'fewer' if a < b else 'more'} people {later} later: {_n(a)} instead of {_n(b)}."
        rows.append(f"Those are the middle values of {far} reruns on each side.")
        if v in ("needed", "sooner"):
            rows.append(counts)
        elif v == "held_back":
            rows.append(f"It happened in {_of(k0, n)} reruns {without}, but in {_of(k1, n)} {other}.")
        elif d["each_again"] is not None:
            if v == "anyway":
                rows.append(f"The event itself did not hang on {he}: it still came in {_of(k0, n)} reruns.")
            v = "changed"
        else:
            v = "changed"
        wide, near = d["around"], d["with_around"]
        if abs(wide - near) < gap / 3 and _alike(wide, near):
            rows.append(f"Within 100 km about as many people lived either way: {_n(wide)} and {_n(near)}.")
    elif v == "thread":
        if k0 < k1:
            head = f"This hung on {he}, but not on {he} alone: it came in {_of(k0, n)} reruns {without}, and {other}, it failed to come in {_of(missed, n)}."
        else:
            head = f"This hung by a thread: it came in {_of(k0, n)} reruns {without}, and {other}, in {_of(k1, n)}."
    elif v == "sooner":
        head = f"{if_not}, this would have come sooner, not later."
        rows.append(counts)
    elif v == "needed":
        head = f"{if_not}, this would {'probably not have happened' if 2 * k0 < n else 'have been less likely'}."
        rows.append(counts)
    elif v == "held_back":
        head = f"{if_not}, this would have been more likely: it came in {_of(k0, n)} reruns, but in {_of(k1, n)} {other}."
    elif v == "anyway":
        head = f"This would have happened {'without ' + who if d['kind'] == 'person' else 'in any case'}{' too' if d['kind'] == 'person' else ''}: it did in {_of(k0, n)} reruns."
    elif v == "luck":
        again = f"it came in only {k0 + k1} of {2 * n} reruns" if k0 + k1 else f"it never came again in {2 * n} reruns"
        head = f"This was luck: {again} of the same years, with {he} or without."
    elif d["each_again"] is None:
        same = d["raw_p_people"] > .3 and _alike(a, b)
        head = f"{if_not}, {place} would have {'fared about the same' if same else 'had'}{':' if same else ''} {_people(a)} {later} later, against {_people(b)}"
        head += "." if same else f", but {far} reruns on each side differ too much among themselves to say it was more than luck."
        v = "anyway" if same else "unclear"
    elif d.get("comes_back") is False:
        head = "The reruns cannot answer this: it did not come back even when nothing was changed."
    else:
        head = f"The reruns do not settle this: it came in {_of(k0, n)} {without} and in {_of(k1, n)} {other}."
    if "machine" in d and d["p_machine"] < SURE:
        m0, m1 = far - d["machine"], far - d["with_machine"]
        line = f"In {_of(m0, far)} reruns {without} {place} had no machine that {d['does']} within {later}; {other}, that was so in {_of(m1, far)}."
        if v in CLEAR:
            rows.insert(0, line)
        else:
            if m0 > m1:
                then = "probably never have had" if 2 * m0 > far else "have been less likely to have"
            else:
                then = "probably have had" if 2 * m0 < far else "have been more likely to have"
            head, v = f"{if_not}, {place} would {then} a machine that {d['does']}.", "changed"
            rows.append(line)
    elif v in ("needed", "anyway") and not grew and d["each_again"] is not None and d["raw_p_people"] > .3 and max(a, b) >= 5 and _alike(a, b):
        rows.append(f"{_cap(later)} later {place} would have been about as large either way.")
    if v in ("needed", "sooner") and not grew and max(a, b) < .5:
        rows.append(f"But it made no lasting difference: {later} later nobody lived at {place} in most of the {far} reruns carried on that far, either way.")
    return head, " ".join([head, *rows]), v
