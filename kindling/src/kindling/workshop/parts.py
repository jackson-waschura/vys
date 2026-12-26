"""What each generic part is made like: sizes, how it couples, how it wears. One block is one cubic metre."""
import numpy as np
from ..core.names import PART, N_PARTS

R_WHEEL = .5          # m, half a block
STROKE = .30          # m, travel of anything that moves back and forth
CYLINDER = .016       # m3 swept by one piston stroke
PLUNGER = .005        # m3 the same where it lifts water, which is far heavier to push

# part: (solid volume m3, inertia radius m, section that carries weight m2, section that carries torque m3)
_T = dict(
    beam=(.03, .1, .02, 4e-3), plate=(.05, .3, .04, 4e-3), shaft=(.02, .05, .01, 2e-4), wheel=(.06, .45, .02, 8e-4),
    gear=(.04, .30, .01, 4e-4), pinion=(.01, .08, .01, 1.5e-4), crank=(.02, .15, .01, 2e-4),
    paddle=(.04, .40, .01, 4e-4), handle=(.005, .30, .005, 1e-4), hammer=(.02, .15, .02, 1e-3),
    blade=(.004, .30, .005, 1e-4), stone=(.08, .30, .06, 1e-3), screw=(.03, .15, .01, 3e-4),
    drum=(.04, .25, .02, 6e-4), vessel=(.05, .35, .04, 1e-3), pipe=(.015, .1, .01, 1e-3), valve=(.01, .1, .01, 1e-3),
    piston=(.008, .15, .02, 6e-4), grate=(.04, .3, .03, 1e-3), weight=(.10, .25, .20, 4e-3), spring=(.01, .1, .01, 6e-4))
TABLE = np.zeros((N_PARTS, 4), np.float32)
TABLE[:, 1:] = 1.
for n, v in _T.items():
    TABLE[PART[n]] = v


def among(*names):
    t = np.zeros(N_PARTS, bool)
    t[[PART[n] for n in names]] = True
    return t


ROTOR = among("shaft", "wheel", "gear", "pinion", "paddle", "stone", "screw", "drum")   # turn about their orient axis
SLIDER = among("beam", "hammer", "piston", "weight", "spring")                          # move along their axis
TOOTHED = among("gear", "pinion")
LIMP = among("paddle", "drum", "handle", "spring")   # may be cloth or rope: they only carry a pull
RIM = among("paddle", "blade")                      # may be mounted on the rim of a wheel beside them
FRAME = among("beam", "plate", "vessel", "grate")   # steadies the moving parts next to it
FLUID = among("vessel", "pipe", "piston")           # share pressure; a valve separates two such rooms
WALL = among("plate", "vessel", "stone", "weight", "grate", "drum", "wheel")  # stops wind and river
BLAST = among("piston", "pipe", "valve", "paddle")  # kept cool by the air it blows
TOOTH_R = np.ones(N_PARTS, np.float32)
TOOTH_R[PART["pinion"]] = .25

# Most important first when a design has more acting parts than the solver has room for.
ACT = np.zeros(N_PARTS, np.int32)
for i, group in enumerate([["wheel"], ["hammer", "blade", "stone", "screw", "drum"], ["handle", "paddle"], ["piston"]]):
    for n in group:
        ACT[PART[n]] = i + 1
