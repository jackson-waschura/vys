"""What to call a machine: its power, its work and its shape as measured, then whose it was and where. No list of machines."""
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.names import EFFECTS, PARTS
from ..economy.needs import melting
from . import yard as Y

_WORK = dict(crush="crusher", cut="cutter", lift="water raiser", warm="hearth", smelt="furnace", haul="hauler", press="press", spin="spinner")
_DRIVE = dict(hands="hand", water="river", wind="wind", fire="fire")
_HEAT = ["warm", "hot", "fierce", "white-hot"]


def _main(prof):
    """(effect it is best at [...], second [...] or -1). Any fire warms a room; what else it does says more. One that
    melts nothing is no furnace."""
    v = melting(prof.effect, prof.temp).max(-2) * Y.UNIT * jnp.ones(K.N_EFFECTS).at[EFFECTS.index("warm")].set(.15).at[EFFECTS.index("smelt")].set(.6)
    a = jnp.argmax(v, -1)
    v1 = jnp.take_along_axis(v, a[..., None], -1)
    rest = jnp.where(jnp.arange(K.N_EFFECTS) == a[..., None], 0., v)
    b = jnp.argmax(rest, -1)
    second = jnp.take_along_axis(rest, b[..., None], -1)[..., 0] > .25 * v1[..., 0]
    return a, jnp.where(second & (v1[..., 0] > 0), b, -1)


def kind_of(prof, handled):
    """[...] int32: source of power (a heat band for furnaces), main work, and whether it does a second job as well.
    Measured, so two machines that look nothing alike can be of one kind."""
    a, b = _main(prof)
    src = jnp.take_along_axis(Y.source_of(prof, handled), a[..., None], -1)[..., 0]
    src = jnp.where(a == Y.SMELT, jnp.searchsorted(jnp.asarray(Y.BANDS), prof.temp.max(-1)), src)
    return (a * 8 + src * 2 + (b >= 0)).astype(jnp.int32)


def kind_text(k):
    a, src, two = k // 8, k % 8 // 2, k % 2
    e = EFFECTS[a]
    return (_HEAT[src] if a == Y.SMELT else _DRIVE[Y.SOURCES[src]]) + " " + _WORK[e] + (" with a second job" if two else "")


def name_design(design, prof, person=None, place=None):
    """'Oru's three-wheeled river crusher of Tamby', from measurements and two names (either may be missing)."""
    a, b = (int(x) for x in _main(prof))
    part = np.asarray(design.part).reshape(-1)
    turns = np.abs(np.asarray(prof.omega).reshape(-1)) > .05
    part = part * turns if (part * turns).any() else part          # idle blocks do not name a machine
    n = np.bincount(part[part > 0], minlength=len(PARTS))
    kind = kind_text(int(kind_of(prof, Y.has_handle(design)))).replace(" with a second job", "")
    if b >= 0:
        kind += " and " + _WORK[EFFECTS[b]]
    # the shape is told by the acting part there is most of
    act = [i for i, p in enumerate(PARTS) if p in ("wheel", "gear", "paddle", "hammer", "blade", "stone", "screw", "drum", "vessel", "piston", "crank", "spring")]
    i = max(act, key=lambda i: n[i]) if n[act].max() > 0 else 0
    many = ["", "", "two-", "three-", "four-", "five-", "six-"]
    shape = "" if not i else (many[n[i]] if n[i] < 7 else "many-") + PARTS[i] + " "
    return (f"{person}'s " if person else "") + shape + kind + (f" of {place}" if place else "")
