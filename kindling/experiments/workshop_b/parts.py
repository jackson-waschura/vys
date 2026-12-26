"""What each generic part is like on its own. Nothing here knows what a part is for in a bigger thing."""
import numpy as np
from kindling.core.names import N_PARTS, PART as P

WORK_S = 60 * 3600.0       # seconds a machine is attended and working in one week
EDGE = 1.0                 # m, side of one block


def table(**kw):
    t = np.zeros(N_PARTS, np.float32)
    for k, v in kw.items():
        t[P[k]] = v
    return t


def members(*names):
    t = np.zeros(N_PARTS, bool)
    t[[P[n] for n in names]] = True
    return t


# m3 of solid material in one block of the part
FILL = table(beam=.03, plate=.04, shaft=.008, wheel=.03, gear=.02, pinion=.004, crank=.01, paddle=.015, handle=.004,
             hammer=.01, blade=.003, stone=.03, screw=.015, drum=.02, vessel=.03, pipe=.01, valve=.005, piston=.015,
             grate=.03, weight=.08, spring=.004)
ROT = members("shaft", "wheel", "gear", "pinion", "paddle", "stone", "screw", "drum")   # spin about `orient`
TOOTHED = members("gear", "pinion")
RADIUS = table(gear=.45, pinion=.15, wheel=.5, stone=.4, drum=.15, screw=.25, paddle=.5, shaft=.05, crank=.15)
RIM_GRIP = members("wheel", "gear", "stone", "drum")       # big enough to be pushed round by the rim
BEARING = table(shaft=.04, wheel=.04, gear=.08, pinion=.08, paddle=.04, stone=.04, screw=.05, drum=.04, crank=.06,
                beam=1., hammer=.3, blade=.5, piston=.05, weight=.3, spring=.3)        # turning: m of bearing radius; sliding: share of weight rubbing
# Section that carries the load: Nm per MPa for turning parts, N per MPa for pushing parts
CARRY = table(shaft=100., wheel=160., gear=90., pinion=30., paddle=110., stone=160., screw=80., drum=160., crank=90.,
              beam=1000., hammer=800., blade=60., piston=700., weight=800., spring=300., handle=60.)
ANY_REC = members("hammer", "weight", "spring", "blade")
FLUID = members("vessel", "pipe", "valve")
PIPE_LIKE = members("pipe", "valve")
WALLS = members("plate", "beam")

THROW = .0955              # m of mean stroke travel per radian of crank (throw .15 m: 4 r / 2 pi)
BLADE_R = .3               # m, tip radius of a spun blade

# People
PUSH_N, WALK = 150.0, 2.0  # stall push (N) and no-load hand speed (m/s): peak 75 W at 1 m/s
CRANK_ARM, RIM_ARM, LEVER = .35, .8, 2.0   # hand travel per radian, or per metre of the pushed part

# Fluids
BORE = .02                 # m2 piston face
PORT = 2e-6                # m3/s per Pa through one open port
WALL_LEAK = 1e-8           # m3/s per Pa through a wall that holds nothing
P0 = 101325.0
STEAM_R, LATENT = 461.0, 2.45e6

# Fire
AIR_HEAT = 3.0e6           # J released per kg of air burned, nearly the same for every fuel
DRAFT = .004               # kg/s of air an open fire draws for itself
SIGMA = 5.67e-8
FACE = .016                # m2 of glowing bed seen through each open side
BED_CHARGE, POT_CHARGE = 1.0, 4.0     # W/K into charge lying in the fire / in a pot beside it
CHARGE_CP, CHARGE_FUSE = 1000.0, 3e5  # J/kg/K, J/kg

# What it takes to do a tonne of work (MJ/t)
SPECIFIC = np.array([60., 15., 0, 0, 0, 0, 40., 300.], np.float32)
