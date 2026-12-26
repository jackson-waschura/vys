"""Tells what mattered and why.

    describe_event(event, book) -> dict      title, text, score 0..1 and causes; `history.Book` calls it for every event
    why(event, run_dir, ...) -> dict         reruns the past with one thing changed and counts what still happens; saved in why.json
    candidates(event, run_dir) -> list       what could be changed to test an event
    rerank(run_dir) -> list                  the events of a finished recording told and scored again from the start
    ensemble(...), judge(...), Change        the pieces of `why`, for experiments
"""
from .chronicle import describe_event, rerank
from .odds import judge

__all__ = ["Change", "candidates", "describe_event", "ensemble", "judge", "rerank", "why"]


def __getattr__(name):              # JAX and the simulation are only loaded when something is rerun
    if name in ("why", "candidates"):
        from . import ask
        return getattr(ask, name)
    if name in ("ensemble", "Change"):
        from . import rerun
        return getattr(rerun, name)
    raise AttributeError(name)
