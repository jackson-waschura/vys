"""Actions from outside the world.

    apply(w, cfg, g, action) -> World     a pure function of the world and the action, so a log replays exactly
    clean(action, n_cells) -> dict        check and complete untrusted JSON; raises BadAction with a readable message
    describe(action) -> str               one sentence about a cleaned action
    catalogue() -> list                   every action with its parameters, ranges and units, as JSON for an interface
    prepare(cfg)                          compile what actions share, so that the first one does not make anyone wait
    BadAction                             the action makes no sense, or not on this world (dead person, no room, ...)

The events of the last week must have been cleared (history does so), or there may be no room for new ones.
Every action emits `god_act` with a = index of its type in KINDS and b = its subject (person uid for strike, inspire and
move; library slot for gift; material slot for ore; plate for fault) or -1. Meteors, eruptions, floods, droughts, fires,
epidemics and founded or lost settlements emit their own events beside it. A quake only strains the crust; `nature`
breaks it the week after and tells of it.

Gifts, for `invent`: a design with `lib.alive & (lib.maker == -1) & (lib.maker_uid == -1)` was left by a god. It has
no knowers, no parents, `lib.step` = when it was left and `lib.site` = row of the settlement nearest to it (-1 if there
was none). Let curious people who live at that site come to understand it, a few per round with a chance that grows
with `temper[curious]`, by setting their know bit; from then on it spreads like any other know-how. Do not evict it for
having no knowers until some years have passed. The site row may since have died: compare `sites.founded <= lib.step`.
"""
import functools
import jax
from .acts import ACTS
from .hand import Hand
from .spec import ACTIONS, KINDS, BadAction, catalogue, clean, describe

__all__ = ["apply", "clean", "describe", "catalogue", "prepare", "BadAction", "ACTIONS", "KINDS"]


@functools.lru_cache(maxsize=1)
def _bench():
    try:
        from ..workshop import evaluate
    except ImportError as e:
        raise BadAction("the workshop is not available, so the machine cannot be measured") from e
    return jax.jit(evaluate)


def measure(design, mats, causes):
    """What the workshop finds out about one machine."""
    return _bench()(design, mats, causes)


def apply(w, cfg, g, action):
    a = clean(action, cfg.n_cells)
    H = Hand(w, cfg, g, a)
    act = ACTS[a["type"]]
    mag, subject = act(H, a, measure) if a["type"] == "gift" else act(H, a)
    H.tell("god_act", a.get("cell", -1), mag, a=KINDS.index(a["type"]), b=subject)
    return H.finish()


def prepare(cfg):
    from ..core.grid import make_grid
    from ..core.state import empty_world
    from . import acts, ground
    w = empty_world(cfg, jax.random.PRNGKey(0))
    H = Hand(w, cfg, make_grid(cfg.n_face), {})
    H["land.height"][:] = -1000                 # one island with somebody on it: a flat world would take minutes to drain
    H["land.height"][0] = 1
    H["ppl.alive"][0], H["sites.alive"][0], H["sites.cell"][0] = True, True, 0
    ground.reroute(H)
    H.kill(H["ppl.alive"].copy(), "accident")
    acts._habit(H, "star scar", 10)
    H.tell("god_act", 0, 1)
    H.finish()
