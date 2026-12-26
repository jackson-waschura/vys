"""What one block of each part is: how much stuff it takes, how strong it is, what it can touch.

One block is BLOCK metres wide. All numbers describe a part on its own; nothing here knows about combinations.
"""
import numpy as np

from kindling.core.names import N_PARTS, PART

BLOCK = 0.6            # m
AREA = BLOCK * BLOCK
STROKE = 0.3           # m, travel of anything that moves back and forth
SLIDE = 2 * STROKE / (2 * np.pi)   # mean speed (m/s) of a slider per rad/s of its cycle
WEEK = 604800.0
MAX_CREW = 8

# m3 of material in one block of each part
VOLUME = dict(beam=.02, plate=.03, shaft=.004, wheel=.03, gear=.02, pinion=.006, crank=.006, paddle=.012, handle=.003,
              hammer=.01, blade=.003, stone=.04, screw=.012, drum=.02, vessel=.03, pipe=.008, valve=.008, piston=.025,
              grate=.02, weight=.03, spring=.004)
# m3: torque carried (N m) = strength (Pa) * this. For sliders the "torque" is force * SLIDE.
SECTION = dict(shaft=1e-4, wheel=1e-4, gear=.8e-4, pinion=.5e-4, crank=.6e-4, paddle=.6e-4, stone=3e-4, screw=.8e-4,
               drum=1.2e-4, blade=.4e-4, hammer=6e-5, piston=6e-5, weight=1e-4, spring=3e-5)
RADIUS = dict(wheel=.28, gear=.45, pinion=.15, paddle=.24, stone=.28, drum=.15, blade=.28, screw=.15, shaft=.04, crank=.15)


def table(d, default=0.):
    a = np.full(N_PARTS, default, np.float32)
    for k, v in d.items():
        a[PART[k]] = v
    return a


def flags(*names):
    a = np.zeros(N_PARTS, bool)
    a[[PART[n] for n in names]] = True
    return a


VOL, SEC, RAD = table(VOLUME), table(SECTION), table(RADIUS)
ROTARY = flags("shaft", "wheel", "gear", "pinion", "crank", "paddle", "stone", "screw", "drum")   # blade: see physics
SLIDER = flags("hammer", "piston", "weight", "spring")
TOOTHED = flags("gear", "pinion")
RIM = flags("wheel", "gear", "stone", "drum")       # wide enough to be pushed round by the edge
PLUMBING = flags("pipe", "valve", "vessel", "piston", "screw")
BLOCKS_FLOW = flags("plate", "vessel", "drum", "stone")
HOLDS = flags("beam", "plate")                       # carries bearings
AIRY = flags("empty", "paddle", "handle", "shaft", "crank", "beam", "blade", "spring")    # an open pipe end can spill past these
