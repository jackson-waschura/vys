"""The workshop: put blocks together, let water, wind, hands and fire act on them, and measure what happens.

evaluate(design, mats, causes) -> Profile                one design; vmap over it
measure(design, mats, causes) -> (Profile, info)         also where the power went, block by block
random_design(key, avail), mutate(key, design, avail), join(key, a, b), is_valid(design), settle(design)
describe(design, profile, mats=None) -> str              plain words from what was measured
explain(design, info, probe) -> str                      the energy books for one test condition
blend(profile, speed, wind, temp) -> (effect, temp, fuel) at a real place
"""
from ..economy.blend import blend, weights
from .designs import is_valid, join, mutate, random_design, settle
from .physics import evaluate, measure
from .words import describe, explain

__all__ = ["evaluate", "measure", "random_design", "mutate", "join", "is_valid", "settle", "describe", "explain", "blend", "weights"]
