"""Static sizes. A Cfg is hashable, so pass it to jit as a static argument."""
import dataclasses

STEPS_PER_YEAR = 52      # one step is one week
STEPS_PER_SEASON = 13    # a recorded frame is one season
RADIUS_KM = 300.0

# Goods and materials share one index space of N_MATS slots.
WOOD, FIBRE, GRAIN, MEAT = 0, 1, 2, 3
N_LIVING = 4             # same meaning on every planet
N_MINERAL = 12           # slots 4..15, properties rolled per planet
N_RAW = N_LIVING + N_MINERAL
N_MATS = 48              # slots 16..47 are filled when a process first makes something new

DESIGN_SHAPE = (6, 5, 4)   # x (along the river), y (up), z (across). Machine block grid.
N_BLOCKS = 120
N_PROBES = 8
N_EFFECTS = 8
N_JOBS = 10
N_PLAN = 8
N_TEMPER = 8
KNOW_WORDS = 16          # 512 know-how bits per person
MACHINE_SLOTS = 6        # machines per site
LINKS = 6                # neighbour sites per site
LINK_PATH = 24           # recorded path cells per link
EVENTS_PER_STEP = 16


@dataclasses.dataclass(frozen=True)
class Cfg:
    n_face: int = 64           # cells along a cube-face edge
    max_people: int = 16384
    max_sites: int = 512
    max_designs: int = 256     # <= KNOW_WORDS * 32
    protos: int = 128          # prototypes tested per invention round
    invent_every: int = 4      # steps between invention rounds

    @property
    def n_cells(self):
        return 6 * self.n_face * self.n_face


TIERS = {
    "test": Cfg(16, 1024, 64, 64, 32, 4),
    "small": Cfg(48, 8192, 256, 256, 128, 4),
    "laptop": Cfg(96, 32768, 1024, 512, 256, 4),
    "desktop": Cfg(256, 262144, 8192, 512, 2048, 2),
    "full": Cfg(512, 1048576, 32768, 512, 8192, 1),
}
