"""Making designs blindly, checking they are one standing thing, and saying in words what was measured."""
import jax
import jax.numpy as jnp
import numpy as np

from kindling.core import config as K
from kindling.core.names import EFFECTS, N_PARTS, PARTS, PROBES, P as PR
from kindling.core.state import Design
from .physics import NBR, UNIT, _Y, _pad, _together


def _standing(full):
    lab, _, _ = _together(full[:, None] & _pad(full)[NBR])
    return full & (lab[:, None] == jnp.where(full & (_Y == 0), lab, -1)[_Y == 0]).any(-1)


def is_valid(design: Design):
    """Every index in range, at least one block, and every block joined to the ground through its neighbours."""
    part = design.part.reshape(-1)
    full = part > 0
    inside = ((part >= 0) & (part < N_PARTS) & (design.orient.reshape(-1) >= 0) & (design.orient.reshape(-1) < 6)
              & (design.mat.reshape(-1) >= 0) & (design.mat.reshape(-1) < K.N_MATS)).all()
    return inside & full.any() & (_standing(full) == full).all()


def settle_design(design: Design) -> Design:
    """Drop blocks that nothing holds up. Useful after a blind change."""
    keep = _standing(design.part.reshape(-1) > 0).reshape(K.DESIGN_SHAPE)
    return jax.tree.map(lambda a: jnp.where(keep, a, 0), design)


def _pick(key, mask):
    return jax.random.categorical(key, jnp.where(mask, 0., -jnp.inf))


def random_design(key, avail_mats_mask, smallest=2, largest=10) -> Design:
    """A blind heap of 2..10 touching blocks that stands on the ground. Nothing about it is meant."""
    kn, ks, kp, ko, km = jax.random.split(key, 5)
    n = jax.random.randint(kn, (), smallest, largest + 1)
    full = jnp.zeros(K.N_BLOCKS, bool)
    for i, k in enumerate(jax.random.split(ks, largest)):
        near = ~full & (_pad(full)[NBR].any(-1) if i else jnp.asarray(_Y == 0))
        full = full.at[_pick(k, near)].set(True) if i == 0 else jnp.where(i < n, full.at[_pick(k, near)].set(True), full)
    shape = K.DESIGN_SHAPE
    full = full.reshape(shape)
    part = jax.random.randint(kp, shape, 1, N_PARTS)
    orient = jax.random.randint(ko, shape, 0, 6)
    mat = jax.random.categorical(km, jnp.where(avail_mats_mask, 0., -jnp.inf), shape=shape).astype(jnp.int32)
    return jax.tree.map(lambda a: jnp.where(full, a, 0).astype(jnp.int32), Design(part, orient, mat))


# --- words, from measurements only -----------------------------------------------------------------------------

_DOES = dict(crush=("crushes {} a week", "t"), cut=("cuts {} a week", "t"), press=("presses {} a week", "t"),
             spin=("spins {} of fibre a week", "t"), haul=("pulls with {}", "kW"), warm=("gives {} of warmth", "kW"),
             lift=("raises {} of water by a metre each week", "m3"), smelt=("heats {} of charge a week", "t"))
_WHERE = ["in still air and still water", "in a gentle river", "in a fast river", "in a fresh wind", "in a gale",
          "in a gentle river with a fresh wind", "in calm deep frost", "in a frosty wind"]
_COUNT = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def _amount(v, unit):
    if unit == "t" and v < 1:
        v, unit = v * 1000, "kg"
    if unit == "kW" and v < 1:
        v, unit = v * 1000, "W"
    if unit == "m3":
        v = v * 1000
    r = float(f"{v:.2g}")
    return f"{int(r):,} {unit}" if r >= 10 else f"{r:g} {unit}"


def _mat_word(props, i):
    try:
        from kindling.materials import describe_material
        words = describe_material(np.asarray(props))
        return words if len(words) < 60 else f"material {i}"
    except Exception:   # fallback while the materials package is not there
        p = np.asarray(props)
        kind = ("fibre" if p[PR["fibrous"]] > .6 else "fuel" if p[PR["energy"]] > 2 and i else "wood" if p[PR["energy"]] > 2
                else "metal" if p[PR["conduct"]] > .4 and p[PR["toughness"]] > .4 else "stone" if p[PR["strength"]] > 8 else "earth")
        return kind if kind == "wood" else f"{'hard' if p[PR['hardness']] > 5 else 'soft'} {kind}"


def _join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def describe(design: Design, profile, mats=None) -> str:
    """Plain words about one machine. Only counts blocks and reads numbers off the test bench."""
    eff = np.asarray(profile.effect)
    n = int((np.asarray(design.part) > 0).sum())
    mass = np.asarray(profile.mass)
    head = f"{_COUNT[n] if n < len(_COUNT) else n} block{'s' * (n != 1)}"
    if mats is not None and mass.sum() > 0:
        top = [i for i in np.argsort(-mass, kind="stable")[:2] if mass[i] > .1 * mass.sum()]
        words = list(dict.fromkeys(_mat_word(mats.props[i], i) for i in top))
        head += " of " + _join(words)
    head = head[0].upper() + head[1:] + f", {_amount(mass.sum() / 1000, 't')} in all."
    score = eff / UNIT
    out = [head]
    if score.max() <= 1:
        return " ".join(out + ["Does nothing worth noticing."])
    steady = [e for e in range(8) if eff[:, e].min() > .7 * eff[:, e].max() and score[:, e].max() > 1]
    best = int(np.argmax(score.sum(-1)))
    say = lambda p, es: _join([_DOES[EFFECTS[e]][0].format(_amount(eff[p, e], _DOES[EFFECTS[e]][1])) for e in es])
    some = [e for e in np.argsort(-score.max(0), kind="stable") if score[:, e].max() > 1 and e not in steady][:3]
    if steady:
        s = say(best, sorted(steady, key=lambda e: -score[best, e])[:3])
        out.append(s[0].upper() + s[1:] + ", whatever the weather.")
    if some:
        p = int(np.argmax(eff[:, some[0]]))
        s = say(p, [e for e in some if score[p, e] > 1])
        out.append(f"{_WHERE[p][0].upper()}{_WHERE[p][1:]} it {s}.")
        idle = [q for q in (0, 1, 2, 3, 6) if eff[q, some[0]] < .05 * eff[p, some[0]]]
        if idle:
            out.append(f"It stands idle {_join([_WHERE[q] for q in idle[:3]])}.")
        elif eff[:, some[0]].min() < .5 * eff[p, some[0]]:
            q = int(np.argmin(eff[:, some[0]]))
            out.append(f"It does far less {_WHERE[q]}.")
    temp, fuel = np.asarray(profile.temp), np.asarray(profile.fuel)
    if fuel.max() > 1:
        out.append(f"Its fire takes {_amount(fuel.max() / 1000, 't')} of fuel a week and brings a charge to {round(float(temp.max()), -1):.0f} C.")
    power = np.asarray(profile.power)
    if power.max() > 1:
        out.append(f"Up to {_amount(power.max() / 1000, 'kW')} turns inside it.")
    crew = float(profile.crew)
    out.append("Works almost untended." if crew < .75 else f"Needs {_COUNT[int(round(crew))]} {'people' if round(crew) > 1 else 'person'}.")
    life, burst = float(profile.life), float(profile.burst)
    out.append(f"Lasts about {life / 52:.0f} years." if life > 104 else f"Worn out in {max(life, 1):.0f} weeks.")
    if burst > .02:
        out.append(f"Dangerous: about {min(burst, 1):.0%} chance of a violent failure each week.")
    if not bool(profile.ok):
        out.append("It does not hold together.")
    return " ".join(out)


def blend(profile, speed, wind, temp):
    """Profile effect [..., N_EFFECTS] at real conditions: probes weighted by nearness, water and wind power growing
    with the cube of speed between them."""
    pr = jnp.asarray(np.array(PROBES, np.float32))
    c = lambda s, w, t: jnp.stack([(s / 2.5) ** 2 * 2, (w / 14) ** 2 * 2, t / 25], -1)
    d = ((c(jnp.asarray(speed, jnp.float32), jnp.asarray(wind, jnp.float32), jnp.asarray(temp, jnp.float32))[..., None, :]
          - c(pr[:, 0], pr[:, 1], pr[:, 2])) ** 2).sum(-1)
    w = 1 / (d + 1e-3) ** 2
    return ((w / w.sum(-1, keepdims=True))[..., None] * profile.effect).sum(-2)
