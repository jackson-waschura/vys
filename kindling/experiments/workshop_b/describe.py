"""Plain words for a design, from what was measured: the profile, and what its busy blocks were seen doing."""
import numpy as np
from kindling.core.names import EFFECTS, P as PR, PARTS, PROBES
from .parts import WORK_S

DOES = {"crush": ("breaks", "t of grain or ore a week"), "cut": ("cuts", "t a week"), "lift": ("raises water", "thousand m3-metres a week"),
        "warm": ("gives", "kW of warmth"), "smelt": ("heats", "t of charge a week"), "haul": ("pulls with", "kW"),
        "press": ("shapes", "t a week"), "spin": ("spins", "kg of fibre a week")}
TYPICAL = np.array([.05, .2, 1., 3., .15, .07, .1, .003])       # what one person or one open fire manages; for ranking only
PLURAL = {"grate": "fires"}


def _num(x):
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}" if x >= 1 else f"{x:.2g}"


def _where(p):
    v, wind, t = PROBES[p]
    s = f"a {v:g} m/s river" if v > 0 else f"a {wind:g} m/s wind" if wind > 2 else "still weather"
    if v > 0 and wind > 2:
        s += f" with a {wind:g} m/s wind"
    return s + (" in deep frost" if t < 0 else "")


def _word(props):
    try:
        from kindling.materials import describe_material
        return describe_material(np.asarray(props))
    except Exception:                                   # fallback while kindling.materials is being written
        p = np.asarray(props)
        return ("burnable stuff" if p[PR["energy"]] > 3 else "metal" if p[PR["conduct"]] > .5 else "stone")


def describe(design, profile, mats=None) -> str:
    part = np.asarray(design.part)
    n = int((part > 0).sum())
    eff = np.asarray(profile.effect)
    if n == 0:
        return "Nothing."
    if not bool(profile.ok):
        return f"A pile of {n} parts that " + ("bursts." if profile.burst > .5 else "breaks at once." if profile.life < 3 else "does nothing useful.")
    p, e = np.unravel_index(np.argmax(eff / TYPICAL), eff.shape)
    verb, unit = DOES[EFFECTS[e]]
    amount = eff[p, e] * (1000 if EFFECTS[e] == "spin" else 1)
    if EFFECTS[e] == "smelt":
        text = f"Heats {_num(amount)} t of charge a week to {profile.temp[p]:.0f} C"
    elif EFFECTS[e] == "lift":
        text = f"Raises {_num(amount)} thousand tonne-metres of water a week"
    else:
        text = f"{verb.capitalize()} {_num(amount)} {unit}"
    text += f" in {_where(p)}"
    crew, fuel = float(profile.crew), float(profile.fuel[p])
    by = []
    if crew > 0:
        by.append(f"{crew:.0f} " + ("person" if round(crew) == 1 else "people"))
    if fuel > 1:
        by.append(f"{_num(fuel)} kg of fuel a week")
    text += (", with " + " and ".join(by) if by else ", with nobody pushing and nothing burned") + "."
    # which conditions does it live by?
    worth = eff[:, e]
    q = worth / max(worth.max(), 1e-9)
    if worth[0] < .05 * worth.max():
        text += " It needs " + ("running water" if max(q[1], q[2]) > .3 and max(q[3], q[4]) < .3 else
                               "wind" if max(q[3], q[4]) > .3 and max(q[1], q[2]) < .3 else "wind or running water") + "."
    if q[p] > .3 and q[6] < .1 * max(q[0], 1e-9) and q[0] > .3 or (q[7] < .1 * q[3] and q[3] > .3):
        text += " Frost stops it."
    others = [EFFECTS[k] for k in np.argsort(-(eff.max(0) / TYPICAL)) if k != e and eff[:, k].max() > .3 * TYPICAL[k]]
    if others:
        text += " It also gives some " + " and ".join(others[:2]) + "."
    work = [EFFECTS.index(k) for k in ("crush", "cut", "lift", "haul", "press", "spin")]
    k = work[int(np.argmax((eff[0] / TYPICAL)[work]))]
    if crew == 0 and profile.fuel[0] > 1 and eff[0, k] > .02 * TYPICAL[k]:              # still weather, nobody there
        what = eff[0, k] * (1000 if EFFECTS[k] == "spin" else 1)
        text += f" Its fire alone drives it: in still weather, unattended, it {DOES[EFFECTS[k]][0]} {_num(what)} {DOES[EFFECTS[k]][1]}."
    w = float(np.max(profile.power))
    if w > 20:
        text += f" At most {w / 1000:.1f} kW turns inside." if w >= 1000 else f" At most {_num(w)} W turns inside."
    yrs = float(profile.life) / 52
    text += f" Lasts about {_num(yrs)} years." if yrs >= 1.5 else f" Wears out in {_num(float(profile.life))} weeks."
    if profile.burst > .01:
        text += f" Bursts about once in {_num(1 / float(profile.burst))} weeks."
    kinds = np.bincount(part[part > 0], minlength=len(PARTS))
    text += " Made of " + ", ".join(f"{k} {PARTS[i]}{'s' if k > 1 else ''}" for i, k in sorted(enumerate(kinds), key=lambda t: -t[1]) if k)
    kg = np.asarray(profile.mass)
    if mats is not None:
        m = int(np.argmax(kg))
        text += f"; {_num(kg.sum())} kg, mostly {_word(np.asarray(mats.props)[m])}"
    return text + "."


def explain(design, led, probe):
    """The energy books for one probe, in words."""
    L = {k: float(np.asarray(getattr(led, k))[probe]) for k in ("water_wind", "crew", "steam", "pumped", "lost", "fire", "flue", "to_steam")}
    u = np.asarray(led.useful)[probe]
    s = [f"in {_where(probe)}: streams give {_num(L['water_wind'])} W, crew {_num(L['crew'])} W, hot fluid {_num(L['steam'])} W"]
    s.append("useful " + ", ".join(f"{EFFECTS[i]} {_num(u[i])} W" for i in range(8) if u[i] > .05) if u.max() > .05 else "nothing useful")
    s.append(f"{_num(max(L['lost'], 0))} W lost to rubbing, slapping and clumsy tools")
    if L["fire"] > 1:
        s.append(f"fire releases {_num(L['fire'] / 1000)} kW, {_num(L['flue'] / 1000)} kW up the flue, {_num(L['to_steam'] / 1000)} kW boils water")
    return "; ".join(s)
