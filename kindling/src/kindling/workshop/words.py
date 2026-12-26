"""Saying in plain words what the bench measured. Nothing here names a kind of machine: it counts parts and reads numbers,
so it cannot flatter a contraption with a title it has not earned."""
import numpy as np

from ..core.names import EFFECTS, PARTS, PROBES
from .physics import UNIT

DOES = dict(crush=("breaks {} fine a week", "t"), cut=("cuts {} a week", "t"), press=("shapes {} a week", "t"),
            spin=("spins {} of fibre a week", "t"), haul=("pulls with {}", "kW"), warm=("gives {} of warmth", "kW"),
            lift=("raises {} of water by a metre each week", "m3"), smelt=("heats {} of charge a week", "t"))
WHERE = ["in still weather", "in a slow river", "in a fast river", "in a fresh wind", "in a gale", "in a slow river with a fresh wind",
         "in calm deep frost", "in a frosty wind"]
COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
_RIVER, _WIND, _FROST = (1, 2), (3, 4), 6


def amount(v, unit):
    v = float(v)
    if unit == "t" and v < 1:
        v, unit = v * 1000, "kg"
    if unit == "kW" and v < 1:
        v, unit = v * 1000, "W"
    if unit == "m3":
        v = v * 1000
    r = float(f"{v:.2g}")
    return f"{int(r):,} {unit}" if r >= 10 else f"{r:g} {unit}"


def _list(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _count(n):
    return COUNT[n] if n < len(COUNT) else str(n)


def _stuff(props):
    from ..materials import describe_material
    return describe_material(np.asarray(props))


def describe(design, profile, mats=None) -> str:
    part, eff = np.asarray(design.part), np.asarray(profile.effect, float)
    n, mass = int((part > 0).sum()), np.asarray(profile.mass, float)
    if not n:
        return "Nothing at all."
    kinds = np.bincount(part[part > 0], minlength=len(PARTS))
    top = sorted((i for i in range(len(PARTS)) if kinds[i]), key=lambda i: (-kinds[i], i))
    made = _list([f"{_count(int(kinds[i]))} {PARTS[i]}{'s' if kinds[i] > 1 else ''}" for i in top[:5]]
                 + ([f"{_count(sum(int(kinds[i]) for i in top[5:]))} more"] if len(top) > 5 else []))
    made = made[0].upper() + made[1:]
    of = f", {amount(mass.sum() / 1000, 't')}"
    if mats is not None and mass.sum() > 0:
        of += " in all, mostly " + _stuff(np.asarray(mats.props)[int(mass.argmax())])
    out = [made + of + "."]
    temp, fuel, crew, life, burst = np.asarray(profile.temp), np.asarray(profile.fuel), float(profile.crew), float(profile.life), float(profile.burst)
    score = eff / UNIT
    if not bool(profile.ok):
        out.append("It bursts." if burst > .5 else "It shakes itself to pieces at once." if life < 3 else
                   "It does not hold together." if score.max() > 1 else "It does nothing worth noticing.")
        return " ".join(out)
    say = lambda p, es: _list([DOES[EFFECTS[e]][0].format(amount(eff[p, e], DOES[EFFECTS[e]][1])) for e in es])
    worth = score / (1 + .9 * np.isin(np.arange(8), [3, 4]) * 9)             # any fire warms and bakes; what else it does says more
    first = int(np.argmax(worth.max(0)))
    p = int(np.argmax(eff[:, first] - 1e-6 * np.arange(8)))
    also = [e for e in np.argsort(-worth[p], kind="stable") if e != first and score[p, e] > 1 and worth[p, e] > .05 * worth[p, first]][:2]
    q = eff[:, first] / eff[p, first]
    steady = q.min() > .85
    s = say(p, [first, *also])
    lead = "whatever the weather" if steady else WHERE[p]
    out.append(f"{lead[0].upper()}{lead[1:]} it {s}" + (f", the charge reaching {round(float(temp[p]), -1):.0f} C." if EFFECTS[first] == "smelt" or 4 in also else "."))
    if not steady:
        river, wind, calm = max(q[list(_RIVER)]), max(q[list(_WIND)]), q[0]
        if calm < .05:
            out.append("It needs " + ("running water" if river > 5 * wind else "wind" if wind > 5 * river else "wind or running water") + ".")
            if river > 5 * wind and q[1] < .02:
                out.append("A slow river will not move it.")
            if wind > 5 * river and q[3] < .02:
                out.append("Only a gale moves it.")
        elif p:
            out.append(f"With no river or wind it still manages {round(100 * calm):.0f}% of that.")
        if calm > .05 and q[_FROST] < .5 * calm or (calm < .05 and river > 5 * wind):
            out.append("Frost stops it.")
    if fuel.max() > 1:
        out.append(f"It burns {amount(fuel[p] / 1000, 't')} of fuel a week.")
    work = [i for i, e in enumerate(EFFECTS) if e not in ("warm", "smelt")]
    if fuel[0] > 1 and (part != PARTS.index("handle")).all() and score[0, work].max() > 1:
        out.append("With nobody pushing and no wind or water, fire alone drives it.")
    watts = float(np.max(profile.power))
    if watts > 1:
        out.append(f"Up to {amount(watts / 1000, 'kW')} turns inside it.")
    out.append("Works almost untended." if crew < .4 else "Needs someone now and then." if crew < .8 else
               f"Needs {_count(int(round(crew)))} {'people' if round(crew) > 1 else 'person'}.")
    out.append(f"Lasts about {life / 52:.0f} years." if life > 104 else f"Worn out in {max(life, 1):.0f} weeks.")
    if burst > .003:
        out.append("Very likely to burst." if burst > .3 else f"It fails dangerously about once in {amount(1 / burst, 'weeks')}.")
    return " ".join(out)


def explain(design, info, probe=0) -> str:
    """The energy books for one test condition, from `measure`'s second result."""
    g = {k: float(np.asarray(info[k])[probe]) for k in ("hands_w", "flow_w", "steam_w", "heat_w", "pulse_w", "warm_w", "charge_w", "hours")}
    river, wind, air = PROBES[probe]
    s = [f"River {river:g} m/s, wind {wind:g} m/s, air {air:g} C: people give {amount(g['hands_w'] / 1000, 'kW')}, streams "
         f"{amount(g['flow_w'] / 1000, 'kW')}, steam and hot gas {amount(g['steam_w'] / 1000, 'kW')}"]
    u = np.asarray(info["work"])[probe]
    s.append("useful: " + (", ".join(f"{EFFECTS[i]} {amount(u[i] / 1000, 'kW')}" for i in range(8) if u[i] > .05) or "nothing"))
    if g["heat_w"] > 1:
        s.append(f"the fire gives {amount(g['heat_w'] / 1000, 'kW')}: {amount(g['warm_w'] / 1000, 'kW')} warms the room, "
                 f"{amount(g['charge_w'] / 1000, 'kW')} the charge, the rest goes up in smoke or steam")
    s.append(f"it runs {g['hours'] / 3600:.0f} hours a week")
    return "; ".join(s) + "."
