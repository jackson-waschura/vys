"""What a god may ask for, and turning whatever arrives over the wire into a safe, complete action."""
import difflib
import math
from ..core.config import N_LIVING, N_MATS, N_MINERAL
from ..core.names import N_PARTS, ORIENTS, TEMPERS


class BadAction(ValueError):
    """The action cannot be carried out. The message is written for the person who asked."""


N_BLOCKS = 120
PLACE = ("cell", "radius_km", "amount")

# type -> (what it does, {parameter: (default or None if required, lowest, highest, meaning)})
ACTIONS = {
    "raise": ("Push the ground up. The sea keeps its volume, so filling it floods other coasts.", {
        "radius_km": (30., 3., 400., "distance at which the change has faded to nothing"),
        "amount": (400., 1., 6000., "metres at the centre")}),
    "lower": ("Press the ground down; below sea level it becomes sea.", {
        "radius_km": (30., 3., 400., "distance at which the change has faded to nothing"),
        "amount": (400., 1., 6000., "metres at the centre")}),
    "flood": ("Fill the low ground around a place with water. It drains away over the following weeks.", {
        "radius_km": (25., 3., 200., "how far the water reaches"),
        "amount": (4., .2, 40., "metres of water above the ground at the centre")}),
    "river": ("Cut a channel from here downhill to the sea or to `to_cell`. It carries whatever drains into it.", {
        "amount": (40., 1., 1500., "metres the source is cut below its surroundings"),
        "radius_km": (8., 3., 100., "distance around the source from which water is drawn in"),
        "to_cell": (-1, -1, None, "where it should end; -1 finds the easiest way to the sea")}),
    "fault": ("Break a piece of crust loose. Its edge becomes a fault that loads, slips and quakes for ever after.", {
        "radius_km": (60., 15., 400., "size of the loose piece"),
        "amount": (.7, .1, 1., "how fast it grinds against the crust around it")}),
    "ore": ("Put ore in the ground, or take it away.", {
        "radius_km": (15., 3., 200., "extent of the deposit"),
        "amount": (3000., -1e6, 1e6, "kilotonnes in all; negative removes"),
        "mineral": (None, 0, N_MINERAL - 1, "which mineral, 0 to 11 (material slot minus 4)")}),
    "climate": ("Change the numbers the planet runs on. Weather follows over months and years.", {
        "d_temp": (0., -40., 40., "degrees warmer in the long run, reached by changing the sun"),
        "sea_m": (0., -3000., 3000., "metres the sea rises"),
        "water": (None, .02, .95, "share of the surface under the sea"),
        "sun": (None, .6, 1.6, "brightness, 1 = Earth-like"),
        "tilt": (None, 0., 60., "degrees the axis leans"),
        "ecc": (None, 0., .5, "how stretched the orbit is"),
        "year_scale": (None, .5, 30., "length of the climate year in ordinary years"),
        "uv": (None, 0., 1., "dangerous light"),
        "day_hours": (None, 6., 200., "length of a day"),
        "gravity": (None, 3., 20., "m/s2"),
        "air": (None, .3, 4., "kg/m3 at sea level"),
        "tectonics": (None, 0., 1., "how fast faults load")}),
    "drought": ("Leave the land as a year without rain would: dry ground, failed crops, most of the game dead. Rain mends it slowly.", {
        "radius_km": (80., 3., 500., "extent"),
        "amount": (.9, .05, 1., "share of the soil water, snow and rivers taken")}),
    "quake": ("Load the crust past what it can bear. It gives way next week, and may set off its neighbours.", {
        "radius_km": (35., 3., 200., "size of the patch that breaks, which sets the magnitude; 35 is about 7.6"),
        "amount": (1., .1, 1., "strain loaded; much under 1 and the rupture soon stops")}),
    "eruption": ("Open a volcano. It buries what is near, shades the sky, and leaves good soil downwind.", {
        "amount": (.4, .02, 1., "size; at 1 the whole planet dims"),
        "radius_km": (0., 0., 200., "burnt radius; 0 lets the size decide")}),
    "meteor": ("Drop a rock from space: crater, blast, fires, dust winter, tsunami at sea, deep ore laid bare.", {
        "amount": (500., 20., 5000., "diameter of the rock in metres"),
        "speed_kms": (20., 5., 60., "speed on arrival"),
        "radius_km": (0., 0., 120., "choose the crater's radius and let the rock follow; 0 uses `amount`")}),
    "plague": ("Sickness in every settlement within reach. It spreads and fades on its own from there.", {
        "radius_km": (40., 3., 400., "reach"),
        "amount": (.7, .05, 1., "severity")}),
    "protect": ("Mend a place once: faults relaxed, air and water clean, people healed. It does not last by itself.", {
        "radius_km": (40., 3., 400., "reach"),
        "amount": (1., .05, 1., "how complete the mending is")}),
    "strike": ("Lightning. With `uid` it kills that person; without, it hits the place and may start a wildfire.", {
        "uid": (-1, -1, 2**31 - 1, "person; -1 strikes the place"),
        "radius_km": (6., 1., 60., "reach when striking a place"),
        "amount": (.3, 0., 1., "chance of death at the centre when striking a place")}),
    "inspire": ("Bend characters for good. Children inherit it.", {
        "uid": (-1, -1, 2**31 - 1, "one person; -1 touches everyone in reach"),
        "radius_km": (15., 1., 200., "reach"),
        "amount": (.6, -2., 2., "how far to push the trait; negative pushes the other way"),
        "temper": ("curious", tuple(TEMPERS), None, "which trait")}),
    "move": ("Carry a person, and what they know, somewhere else.", {
        "uid": (None, 0, 2**31 - 1, "person"),
        "to_cell": (None, 0, None, "destination: a settlement there, or new ground"),
        "party": (0, 0, 400, "how many of their family, followers and neighbours go along")}),
    "gift": ("Leave a working machine in a field. Nobody understands it yet.", {
        "design": (None, None, None, "{part, orient, mat}: 120 block numbers each, index x*20 + y*4 + z")}),
}
KINDS = list(ACTIONS)                    # god_act events carry an index into this list as `a`. Append only.
NO_PLACE = {"climate", "move"}
CELL_OPTIONAL = {"strike", "inspire"}    # when uid says who


def _hint(name, known):
    near = difflib.get_close_matches(str(name)[:40], list(known), 1, .5)
    return f"; did you mean '{near[0]}'?" if near else ""


def _num(name, v, whole=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadAction(f"'{name}' must be a number")
    try:
        ok = math.isfinite(v)
    except OverflowError:
        ok = False
    if not ok or abs(v) > 1e15:
        raise BadAction(f"'{name}' must be an ordinary finite number")
    if whole:
        if v != int(v):
            raise BadAction(f"'{name}' must be a whole number")
        return int(v)
    return float(v)


def _cell(name, v, n_cells, low=0):
    c = _num(name, v, True)
    if not low <= c < n_cells:
        raise BadAction(f"'{name}' is {c}, but this planet's cells run from 0 to {n_cells - 1}")
    return c


def _design(d):
    if not isinstance(d, dict):
        raise BadAction("'design' must be an object with part, orient and mat")
    out = {}
    for k, top in (("part", N_PARTS), ("orient", len(ORIENTS)), ("mat", N_MATS)):
        v, flat = d.get(k), []
        if not isinstance(v, list):
            raise BadAction(f"'design.{k}' must be a list of {N_BLOCKS} whole numbers")
        todo = [(v, 0)]
        while todo and len(flat) <= N_BLOCKS:           # nested [6][5][4] lists are welcome too
            x, depth = todo.pop()
            if isinstance(x, list):
                if depth > 2 or len(x) > N_BLOCKS:
                    raise BadAction(f"'design.{k}' is not shaped like [120] or [6][5][4]")
                todo += [(y, depth + 1) for y in reversed(x)]
            else:
                i = _num(f"design.{k}", x, True)
                if not 0 <= i < top:
                    raise BadAction(f"'design.{k}' holds {i}; it must be 0 to {top - 1}")
                flat.append(i)
        if len(flat) != N_BLOCKS:
            raise BadAction(f"'design.{k}' must hold exactly {N_BLOCKS} blocks")
        out[k] = flat
    if not any(out["part"]):
        raise BadAction("the design has no blocks in it")
    # empty blocks carry no meaning, so equal machines get equal logs
    out["orient"] = [o if p else 0 for o, p in zip(out["orient"], out["part"])]
    out["mat"] = [m if p else 0 for m, p in zip(out["mat"], out["part"])]
    return out


def clean(action, n_cells, ignored=None):
    """Untrusted JSON -> complete action of plain Python numbers. Raises BadAction when it makes no sense; numbers outside
    their range are brought inside it. Names of unknown keys are appended to the list `ignored`. Idempotent."""
    if not isinstance(action, dict):
        raise BadAction("an action must be an object such as {\"type\": \"raise\", \"cell\": 12}")
    kind = action.get("type")
    if not isinstance(kind, str) or kind not in ACTIONS:
        raise BadAction(f"unknown action {str(kind)[:40]!r}{_hint(kind, ACTIONS)}")
    spec = ACTIONS[kind][1]
    out = {"type": kind}
    uid = action.get("uid", -1)
    if kind not in NO_PLACE:
        if kind in CELL_OPTIONAL and uid not in (-1, None):
            out["cell"] = _cell("cell", action["cell"], n_cells, -1) if action.get("cell") is not None else -1
        elif action.get("cell") is None:
            raise BadAction(f"'{kind}' needs a cell")
        else:
            out["cell"] = _cell("cell", action["cell"], n_cells)
    if ignored is not None:
        ignored += [str(k)[:40] + _hint(k, spec) for k in list(action)[:50] if k not in spec and k not in ("type", "cell")]
    # the material slot is what the viewer knows a mineral by
    if kind == "ore" and action.get("mineral") is None and action.get("slot") is not None:
        action = {**action, "mineral": _num("slot", action["slot"], True) - N_LIVING}
    for name, (default, lo, hi, _) in spec.items():
        v = action.get(name)
        if v is None:
            if default is None and kind != "climate":
                raise BadAction(f"'{kind}' needs '{name}'")
            if default is not None:
                out[name] = default
        elif name == "design":
            out[name] = _design(v)
        elif name == "temper":
            if v not in lo:
                raise BadAction(f"'temper' must be one of {', '.join(lo)}")
            out[name] = v
        elif name == "to_cell":
            out[name] = _cell(name, v, n_cells, lo)
        elif name == "mineral":
            m = _num(name, v, True)
            if not lo <= m <= hi:
                raise BadAction(f"'mineral' must be {lo} to {hi}")
            out[name] = m
        else:
            whole = isinstance(lo, int)
            v = _num(name, v, whole)
            if name == "uid" and v < lo:
                raise BadAction("'uid' is not a person")
            out[name] = min(max(v, lo), hi)
    if kind == "climate":
        if all(action.get(k) is None for k in spec):
            raise BadAction("'climate' needs something to change: " + ", ".join(spec))
        if out.get("water") is not None and out["sea_m"]:
            raise BadAction("give either 'water' or 'sea_m', not both")
    return out


def describe(action):
    """One plain sentence about a cleaned action, for logs and event text."""
    a, k = action, action["type"]
    r = f" within {a.get('radius_km', 0):.0f} km"
    many = "someone" if a.get("uid", -1) >= 0 else "everyone" + r
    if k == "climate":
        said = {"d_temp": "the sun changed so that it will be {:+.1f} degrees", "sea_m": "the sea moved {:+.0f} m",
                "water": "sea now covers {:.0%}", "sun": "the sun set to {:.2f}", "tilt": "the axis leans {:.0f} degrees",
                "ecc": "the orbit stretched to {:.2f}", "year_scale": "a climate year lasts {:.1f} years",
                "uv": "dangerous light at {:.2f}", "day_hours": "a day lasts {:.0f} hours", "gravity": "gravity {:.1f} m/s2",
                "air": "air of {:.2f} kg/m3", "tectonics": "crust unrest {:.2f}"}
        parts = [s.format(a[n]) for n, s in said.items() if a.get(n) is not None and not (n in ("d_temp", "sea_m") and a[n] == 0)]
        text = ", ".join(parts) or "nothing changed"
        return text[0].upper() + text[1:] + "."
    return {
        "raise": lambda: f"The ground rose by up to {a['amount']:.0f} m{r}.",
        "lower": lambda: f"The ground sank by up to {a['amount']:.0f} m{r}.",
        "flood": lambda: f"{a['amount']:.0f} m of water stood in the low ground{r}.",
        "river": lambda: "A channel opened from here to the sea." if a["to_cell"] < 0 else "A channel opened across the land.",
        "fault": lambda: f"A piece of crust {2 * a['radius_km']:.0f} km across broke loose.",
        "ore": lambda: f"{abs(a['amount']):.0f} kt of ore {'appeared' if a['amount'] > 0 else 'vanished'}{r}.",
        "drought": lambda: f"The ground dried out{r}.",
        "quake": lambda: f"The crust was strained to breaking{r}.",
        "eruption": lambda: "A volcano opened.",
        "meteor": lambda: "A rock fell from the sky.",
        "plague": lambda: f"Sickness broke out{r}.",
        "protect": lambda: f"The land and its people were mended{r}.",
        "strike": lambda: "Lightning killed someone." if a["uid"] >= 0 else "Lightning struck.",
        "inspire": lambda: f"{many[0].upper() + many[1:]} became {'more' if a['amount'] >= 0 else 'less'} "
                           f"{dict(wander='restless', teach='eager to teach').get(a['temper'], a['temper'])}.",
        "move": lambda: "Someone was carried away" + (f", with up to {a['party']} others." if a["party"] else "."),
        "gift": lambda: "A machine that nobody made was left in a field."}[k]()


def catalogue():
    """The table above as JSON for a user interface."""
    return [{"type": k, "text": text, "needs_cell": k not in NO_PLACE,
             "params": [{"name": n, "default": d, "low": lo if not isinstance(lo, tuple) else None, "high": hi,
                         "choices": list(lo) if isinstance(lo, tuple) else None, "text": t,
                         "required": d is None and k != "climate"} for n, (d, lo, hi, t) in ps.items()]}
            for k, (text, ps) in ACTIONS.items()]
