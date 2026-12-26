"""Workshop B: what a pile of parts does, from the parts and their neighbours alone.

    evaluate(design, mats, causes) -> Profile            one design; vmap over it
    evaluate_full(design, mats, causes, probes=None) -> (Profile, Ledger)   also where every watt went
    blend(profile, speed, wind, temp) -> Profile         at one place's weather
    random_design(key, avail), mutate(key, d, avail), join(key, a, b), is_valid(d)
    describe(design, profile, mats) -> str, explain(design, ledger, probe) -> str
"""
from .blend import blend
from .describe import describe, explain
from .gen import is_valid, join, mutate, random_design
from .physics import Ledger, evaluate, evaluate_full

__all__ = ["evaluate", "evaluate_full", "Ledger", "blend", "describe", "explain", "is_valid", "join", "mutate", "random_design"]
