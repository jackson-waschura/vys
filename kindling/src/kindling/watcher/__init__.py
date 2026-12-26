"""Tells what mattered and why.

    describe_event(event, book) -> dict      title, text, score 0..1 and causes; `history.Book` calls it for every event
    Teller()                                 finds stories in the frames that no single event tells; `history.Book` asks it once a season
    retell(run_dir) -> Book                  a finished recording told again from the start, with today's words
    rerank(run_dir) -> list                  the same as a list of events under their recorded ids
    why(event, run_dir, ...) -> dict         reruns the past with one thing changed and counts what still happens; saved in why.json
    candidates(event, run_dir) -> list       what could be changed to test an event
    questions(run_dir) -> list               the events where one person most likely mattered, best first
    lane(...), together(...), judge(...), Change     the pieces of `why`, for experiments
"""
from .chronicle import describe_event
from .odds import judge
from .stories import Teller

__all__ = ["Change", "Teller", "candidates", "describe_event", "judge", "lane", "questions", "rerank", "retell", "together", "why"]


def rerank(run_dir):
    """The events of a recording told and scored again, best knowledge of today; same ids as in its files, nothing written.
    Stories and events that would now be folded away are left out."""
    b = retell(run_dir)
    back = b.old_ids
    return [{**e, "id": back[e["id"]], "causes": sorted(back[c] for c in e["causes"] if c in back)} for e in b.events if e["id"] in back]


def retell(run_dir, stories=True):
    from .again import retell as f
    return f(run_dir, stories)


def _find(event, run_dir):
    from ..history import Recording
    return event if isinstance(event, dict) else next((e for e in Recording(run_dir).events if e["id"] == int(event)), {})


def why(event, run_dir, **kw):
    """See `ask.why`. An entry that sums up years of small events has no single moment to rerun."""
    from . import ask
    e = _find(event, run_dir)
    if e.get("story"):
        return {"text": "This entry sums up many seasons, so there is no single week to replay. Ask about one of the events that led to it.",
                "chain": [*e["causes"], e["id"]], "trials": 0, "same": 0, "without_uid": -1}
    return ask.why(event, run_dir, **kw)


def candidates(event, run_dir, **kw):
    from . import ask
    return [] if _find(event, run_dir).get("story") else ask.candidates(event, run_dir, **kw)


def questions(run_dir, *a, **kw):
    from . import ask
    return ask.questions(run_dir, *a, **kw)


def __getattr__(name):              # JAX and the simulation are only loaded when something is rerun
    if name in ("lane", "together", "Change"):
        from . import rerun
        return getattr(rerun, name)
    raise AttributeError(name)
