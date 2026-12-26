"""What the reruns showed, in a few plain sentences. Pure text, no simulation."""
from .odds import SURE
from .words import _n

CLEAR = ("needed", "held_back", "changed")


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


def tell(d, who=""):
    """(headline, text, verdict) for one tested change, from the numbers `ask._ask` returns.

    verdict, on top of odds.judge: "changed" when it may well have happened anyway but the place went another way without it."""
    n, far, k0, k1 = d["reruns"], d["reruns_far"], d["same"], d["with_same"]
    if_not, place, v = d["change"], d["place"], d["verdict"]
    he = who or "it"
    without = f"without {who}" if d["kind"] == "person" else f"where {who} lived" if d["kind"] == "spared" else "with that change"
    other = {"person": "where somebody else from the same place was lost instead", "spared": f"where {who} died as before"}.get(
        d["kind"], "where nothing was changed")
    a, b = d["people"], d["with_people"]
    grew = d["p_people"] < SURE and abs(a - b) >= max(3, .1 * max(a, b))
    later = _years(d["years"])
    away, missed = n - k0, n - k1
    counts = f"In {_of(away, n)} reruns {without} {d['never']}; {other}, that was so in {_of(missed, n)}."
    rows = []
    if grew:
        gap = abs(a - b)
        if min(a, b) < .5 and a < b:
            head = f"{if_not}, nobody would have lived at {place} {later} later, instead of {_people(b)}."
        else:
            head = f"{if_not}, {place} would have had about {_n(gap)} {'fewer' if a < b else 'more'} people {later} later: {_n(a)} instead of {_n(b)}."
        if v == "needed":
            rows.append(counts)
        elif v == "held_back":
            rows.append(f"It happened in {_of(k0, n)} reruns {without}, but in {_of(k1, n)} {other}.")
        elif d["each_again"] is not None:
            if v == "anyway":
                rows.append(f"The event itself did not hang on {he}: it still came in {_of(k0, n)} reruns.")
            v = "changed"
        else:
            rows.append(f"That is the middle of {far} reruns on each side.")
            v = "changed"
        wide = d["around"] - d["with_around"]
        if abs(wide) < abs(a - b) / 3 or wide * (a - b) < 0:
            rows.append("The country around it would have held about as many people as before: they would have lived elsewhere.")
    elif v == "needed":
        head = f"{if_not}, this would probably not have happened."
        rows.append(counts)
    elif v == "held_back":
        head = f"{if_not}, this would have been more likely: it came in {_of(k0, n)} reruns, but in {_of(k1, n)} {other}."
    elif v == "anyway":
        head = f"This would have happened {'without ' + who if d['kind'] == 'person' else 'in any case'}{' too' if d['kind'] == 'person' else ''}: it did in {_of(k0, n)} reruns."
    elif v == "luck":
        again = f"it came in only {k0 + k1} of {2 * n} reruns" if k0 + k1 else f"it never came again in {2 * n} reruns"
        head = f"This was luck: {again} of the same years, with {he} or without."
    elif d["each_again"] is None:
        head = f"{if_not}, {place} would have fared about the same: {_people(a)} {later} later, against {_people(b)}."
        v = "anyway" if d["raw_p_people"] > .3 else "unclear"
    else:
        head = f"The reruns do not settle this: it came in {_of(k0, n)} {without} and in {_of(k1, n)} {other}."
    if "machine" in d and d["p_machine"] < SURE:
        m0, m1 = far - d["machine"], far - d["with_machine"]
        line = f"In {_of(m0, far)} reruns {without} {place} never had a machine that {d['does']}; {other}, that was so in {_of(m1, far)}."
        if v in CLEAR:
            rows.insert(0, line)
        else:
            head, v = f"{if_not}, {place} would probably {'never have had' if m0 > m1 else 'have had'} a machine that {d['does']}.", "changed"
            rows.append(line)
    elif v in ("needed", "anyway") and not grew and d["each_again"] is not None and d["raw_p_people"] > .3 and max(a, b) >= 5:
        rows.append(f"{_cap(later)} later {place} would have been about as large either way.")
    if v == "needed" and not grew and max(a, b) < .5:
        rows.append(f"But it made no lasting difference: {later} later nobody lived at {place} in most reruns either way.")
    return head, " ".join([head, *rows]), v
