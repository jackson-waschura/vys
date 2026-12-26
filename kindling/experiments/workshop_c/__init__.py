"""Workshop C: machine physics as coupled energy networks. See physics.py for the method."""
from .physics import evaluate, measure
from .variation import is_valid, join, mutate, random_design
from .words import describe, draw


def blend(profile, speed, wind, temp):
    """Mix the test-bench probes for real conditions. Uses economy's version, which the contract says to re-export."""
    from kindling.economy import blend as b
    return b(profile, speed, wind, temp)
