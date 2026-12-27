"""Which earlier events led to this one. Every rule names a mechanism that is in the simulation's code and checks that
place, time and subject fit it. A link says "this fed into that"; how much it mattered is for `why` to measure.

A link can only point back. Within one week `Book` tells the ground first, then raid, conquest, death, split, merge,
collapse, rise, so those can explain each other in that order and no other.
"""
import math
from ..core.names import E as EFFECT, PROCESSES

OPEN_FIRE = 700.          # C, economy.make: what anyone reaches without a furnace
_GOD = ["raise", "lower", "flood", "river", "fault", "ore", "climate", "drought", "quake", "eruption", "meteor", "plague",
        "protect", "strike", "inspire", "move", "gift"]       # order of god.KINDS, append only


def _back(c, kind, now, weeks):
    """Earlier events of a kind, latest first, at most this many weeks old."""
    for e in reversed(c.recent[kind]):
        if now["step"] - e["step"] > weeks:
            return
        yield e


def god_kind(e):
    return _GOD[e["a"]] if 0 <= e["a"] < len(_GOD) else ""


def quake_rim(e):
    """km from its centre to the edge of the ground a quake broke (nature: M = 5 + 4 mag, area 10^(M-4) km2)."""
    return math.sqrt(10 ** (1 + 4 * e["mag"]) / math.pi)


def eruption_size(e):
    return e["mag"] - .25


def _nearby(c, e, kind, weeks, km, ok=lambda x: True):
    return next((x for x in _back(c, kind, e, weeks) if ok(x) and c.km(x["cell"], e["cell"]) <= km), None)


def _harm(c, e, weeks):
    """Disasters told of this very place."""
    out = [x for k in ("famine", "cold_deaths", "epidemic", "quake") for x in _back(c, k, e, weeks)
           if x["a"] == e["a"] >= 0 and (k != "quake" or x["mag"] > .2)]
    out += [x for x in (_nearby(c, e, "eruption", weeks, 25), _nearby(c, e, "raid", 13, 1, lambda r: r["mag"] >= .3)) if x]
    return sorted(out, key=lambda x: -x["step"])


def _killer(c, e):
    """The disaster that week that gave people here at least a 2% chance to die of it (people.disaster), if any. An
    ordinary week takes about one in two thousand."""
    def risk(x):
        km, m = c.km(x["cell"], e["cell"]), min(max(x["mag"], 0.), 1.)
        if x["kind"] == "quake":
            return .2 * m ** 2 if x["a"] >= 0 and km <= 1 and m > .4 else 0.
        return {"eruption": .5, "flood": .1}[x["kind"]] * m * math.exp(-(km / {"eruption": 22, "flood": 8}[x["kind"]]) ** 2)
    best = max(((risk(x), -x["step"], x["id"], x) for k in ("eruption", "flood", "quake") for x in _back(c, k, e, 1)), key=lambda t: t[:3], default=(0,))
    return best[3] if best[0] > .02 else None


def _predecessor(book, root, step, weeks):
    """Uid of the leader whose people `root` took over within the last few weeks."""
    for p in book.peoples.values():
        r = p["roots"]
        for (_, old), (s, new) in zip(r, r[1:]):
            if new == root and 0 <= step - s <= weeks + 13:          # tops are noted once a season
                return old
    return None


def causes(e, c, book):
    """Earlier event dicts, at most a handful."""
    k, out = e["kind"], []
    add = lambda x: out.append(x) if x is not None and all(x is not y for y in out) else None

    if e.get("act") and k != "god_act":
        add(next((x for x in _back(c, "god_act", e, 0) if x.get("act")), None))
        return out

    # --- the ground and the sky
    if k == "quake" and e["a"] < 0:                                  # a god strains the crust, nature breaks it in the next weeks
        add(_nearby(c, e, "god_act", 5, 80, lambda x: god_kind(x) in ("quake", "fault")))
    elif k == "quake":                                               # damage to one place: this week's nearest rupture
        near = [x for x in _back(c, "quake", e, 0) if x["a"] < 0]
        near = [(c.km(x["cell"], e["cell"]) - quake_rim(x), x) for x in near]
        add(min((x for x in near if x[0] < 40), key=lambda x: x[0], default=(0, None))[1])
    elif k == "eruption":                                            # broken ground makes a vent 60 times likelier that week
        near = [x for x in _back(c, "quake", e, 0) if x["a"] < 0]
        add(next((x for x in near if c.km(x["cell"], e["cell"]) <= quake_rim(x) + 15), None))
    elif k == "flood":                                               # the wave of a great quake under the sea
        for x in _back(c, "quake", e, 0):
            M = 5 + 4 * x["mag"]
            if x["a"] < 0 and M > 6.8 and e["mag"] >= .46 and c.km(x["cell"], e["cell"]) <= 1.6 * min((M - 6.6) * 45, 90):
                add(x)
                break
    elif k == "fire":                                                # dry wood
        add(_nearby(c, e, "drought", 13, 40))
    elif k == "freeze":                                              # haze over the sun
        add(next((x for x in _back(c, "eruption", e, 40) if eruption_size(x) >= .4), None))

    # --- hunger, cold, sickness
    elif k == "famine":
        lost = [_nearby(c, e, "drought", 52, 60), _nearby(c, e, "freeze", 40, 40), _nearby(c, e, "flood", 26, 12),
                _nearby(c, e, "fire", 26, 12), _nearby(c, e, "raid", 26, 1, lambda x: x["mag"] >= .3),
                _nearby(c, e, "eruption", 52, 40) or next((x for x in _back(c, "eruption", e, 78) if eruption_size(x) >= .4), None)]
        for x in sorted((x for x in lost if x), key=lambda x: -x["step"])[:2]:
            add(x)
    elif k == "cold_deaths":
        add(next((x for x in _back(c, "quake", e, 26) if x["a"] == e["a"] and x["mag"] > .2), None))        # roofs gone
        add(next((x for x in _back(c, "eruption", e, 52) if eruption_size(x) >= .4), None))
    elif k == "epidemic":
        add(next((x for x in _back(c, "epidemic", e, 26) if x["a"] in c.partners[e["a"]]), None))            # carried by trade
        add(_nearby(c, e, "flood", 13, 12))
        add(next((x for x in _back(c, "famine", e, 13) if x["a"] == e["a"]), None))
    elif k == "site_abandoned":
        for x in _harm(c, e, 52)[:2]:
            add(x)

    # --- who leads
    elif k == "leader_dies":
        add(next((x for x in _back(c, "god_act", e, 1) if god_kind(x) == "strike" and x["b"] == e["a"]), None))
        add(_killer(c, e))
        add(next((x for x in _back(c, "raid", e, 0) if x["cell"] == e["cell"]), None))       # that week, in that place
    elif k == "conquest":
        add(next((x for x in _back(c, "raid", e, 0) if (x["a"], x["b"], x["cell"]) == (e["a"], e["b"], e["cell"])), None))
    elif k == "split":                                               # b leaves a
        add(next((x for x in _back(c, "leader_dies", e, 1) if x["a"] == e["a"]), None))
        if not out:                                                  # people did not swear to the heir
            old = _predecessor(book, e["a"], e["step"], 26)
            add(next((x for x in _back(c, "leader_dies", e, 39) if x["a"] == old), None) if old is not None else None)
        add(next((x for x in _back(c, "conquest", e, 104) if (x["a"], x["b"]) == (e["a"], e["b"])), None))
    elif k == "leader_rises":
        old = _predecessor(book, e["a"], e["step"], 4)
        add(next((x for x in _back(c, "leader_dies", e, 17) if x["a"] == old), None) if old is not None else None)
        for how in ("conquest", "merge"):                            # new followers
            add(max((x for x in _back(c, how, e, 4) if x["a"] == e["a"]), key=lambda x: x["mag"], default=None))         # whoever brought the most
    elif k == "collapse":
        add(next((x for x in _back(c, "leader_dies", e, 4) if x["b"] == e["a"]), None))
        left = [x for x in _back(c, "split", e, 1) if book.cast.get(x["a"], {}).get("site_uid") == e["a"]]
        add(max(left, key=lambda x: x["mag"], default=None))
        add(next((x for x in _harm(c, e, 26) if x["mag"] > .3), None))
    elif k == "raid":                                                # nobody raids their own people
        pair = {e["a"], e["b"]}
        add(next((x for x in _back(c, "split", e, 104) if {x["a"], x["b"]} == pair), None))

    # --- making things. `Book` itself links a machine to its invention and a design to its parents.
    elif k in ("invention", "first_of_kind"):
        d = book.designs.get(e["design"])
        for slot in sorted({m for m, p in zip(d["mat"], d["part"]) if p > 0 and m >= 16}) if d else ():
            add(c.found.get(slot))
    elif k in ("machine_burst", "machine_worn_out"):
        add(c.machines.get((e["site_uid"], e["design"])))
        if k == "machine_worn_out":                                  # nobody left who can mend it
            add(next((x for x in _back(c, "knowhow_lost", e, 520) if x["design"] == e["design"]), None))
    elif k == "knowhow_lost":
        add(next((x for x in _back(c, "leader_dies", e, 5) if x["a"] == e["b"] >= 0), None))
    elif k == "new_material":
        src = next((m["src"] for m in reversed(book.mats) if m["slot"] == e["a"]), None)
        if src:
            for s in src[:2]:
                if s >= 16:
                    add(c.found.get(s))
            process = PROCESSES[src[2]] if 0 <= src[2] < len(PROCESSES) else ""
            need = {"heat": "smelt", "burn": "smelt", "crush": "crush", "spin": "spin", "press": "press"}.get(process)
            for (site, d), built in c.machines.items():
                x = book.designs.get(d)
                if need and site == e["site_uid"] and x and max(p[EFFECT[need]] for p in x["effect"]) > 0 \
                        and (need != "smelt" or max(x["temp"]) > OPEN_FIRE):
                    add(built)
                    break
    return [x for x in out if x is not e][:4]
