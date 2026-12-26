"""Machines put together by hand, to check that the physics lets them work. The simulation never sees these."""
from .build import build
from .testmats import SLOT as M

CU, FE, ST, CL = M["copper"], M["iron"], M["granite"], M["fired clay"]


def examples():
    e = {}
    e["hand hammer"] = build([(2, 0, 1, "hammer", "-y"), (3, 0, 1, "handle", "-x")])
    e["hand saw"] = build([(2, 0, 1, "blade", "+x"), (3, 0, 1, "handle", "-x")])
    e["hand screw"] = build([(2, 0, 1, "screw", "+y"), (2, 1, 1, "handle", "-y")])
    e["quern, axle grip"] = build([(2, 0, 1, "stone", "+y", ST), (2, 1, 1, "handle", "-y")])
    e["quern, rim grip"] = build([(2, 0, 1, "stone", "+y", ST), (3, 0, 1, "handle", "-x")])
    e["hand winch"] = build([(2, 0, 1, "drum", "+z"), (3, 0, 1, "handle", "-x")])
    e["anvil"] = build([(2, 1, 1, "hammer", "-y", FE), (2, 0, 1, "plate", "+y", ST), (3, 1, 1, "handle", "-x")])
    e["water mill, direct"] = build([(2, 0, 0, "paddle", "+z"), (2, 1, 0, "wheel", "+z"), (2, 1, 1, "shaft", "+z"),
                                     (2, 1, 2, "stone", "+z", ST), (2, 0, 1, "beam", "+y"), (2, 0, 2, "beam", "+y")])
    e["water mill, geared up"] = build([(2, 0, 0, "paddle", "+z"), (2, 1, 0, "wheel", "+z"), (2, 1, 1, "gear", "+z"),
                                        (2, 2, 1, "pinion", "+z"), (2, 2, 2, "stone", "+z", ST), (2, 0, 1, "beam", "+y"), (2, 1, 2, "beam", "+y")])
    e["water mill, 3 wide 2 stones"] = build(
        [(2, 0, z, "paddle", "+z") for z in range(4)] + [(2, 1, z, "wheel", "+z") for z in range(3)] + [(2, 1, 3, "gear", "+z"),
         (2, 2, 3, "pinion", "+z"), (2, 2, 2, "stone", "+z", ST), (2, 2, 1, "stone", "+z", ST)])
    e["trip hammer"] = build([(2, 0, 0, "paddle", "+z"), (2, 1, 0, "wheel", "+z"), (2, 1, 1, "shaft", "+z"),
                              (2, 1, 2, "crank", "+x"), (3, 1, 2, "hammer", "-y", FE), (2, 0, 2, "beam", "+y"), (3, 0, 2, "plate", "+y", ST)])
    sails = [(1, 3, 1, "wheel", "+x")] + [(1, y, z, "paddle", "+x") for y, z in ((4, 1), (2, 1), (3, 0), (3, 2))]
    e["wind mill, direct"] = build(sails + [(2, 3, 1, "stone", "+x", ST), (2, 2, 1, "beam", "+y"), (2, 1, 1, "beam", "+y"), (2, 0, 1, "beam", "+y")])
    e["wind mill, geared up"] = build(sails + [(2, 3, 1, "gear", "+x"), (2, 2, 1, "pinion", "+x"), (3, 2, 1, "stone", "+x", ST),
                              (2, 1, 1, "beam", "+y"), (2, 0, 1, "beam", "+y"), (3, 1, 1, "beam", "+y"), (3, 3, 1, "beam", "+y"), (3, 0, 1, "beam", "+y")])
    e["campfire"] = build([(2, 0, 1, "grate", "+y", ST)])
    walls = [(1, 0, 1, "plate", "+x", CL), (3, 0, 1, "plate", "+x", CL), (2, 0, 0, "plate", "+z", CL)]
    e["walled fire"] = build([(2, 0, 1, "grate", "+y", ST)] + walls)
    e["walled fire, chimney"] = build([(2, 0, 1, "grate", "+y", ST)] + walls + [(2, y, 1, "pipe", "+y", CL) for y in (1, 2, 3)])
    bell = [(2, 0, 2, "piston", "+z", 0), (2, 0, 3, "handle", "-z")]
    e["bellows, no valve"] = build([(2, 0, 1, "grate", "+y", ST)] + walls + bell)
    e["bellows, valve"] = build([(2, 0, 1, "grate", "+y", ST)] + walls + bell + [(2, 1, 2, "valve", "-y")])
    e["bellows, valve, coal"] = build([(2, 0, 1, "grate", "+y", ST)] + walls + bell + [(2, 1, 2, "valve", "-y"), (2, 1, 1, "weight", "+y", M["charcoal"])])
    e["fan"] = build([(2, 0, 1, "grate", "+y", ST), (2, 1, 1, "paddle", "+z"), (2, 1, 2, "handle", "-z")] + walls)
    pump = [(2, 0, 1, "valve", "+y", CU), (2, 1, 1, "piston", "+x", CU), (3, 1, 1, "handle", "-x"), (2, 2, 1, "valve", "+y", CU)]
    e["hand pump"] = build(pump)
    e["hand pump, foot valve only"] = build(pump[:3] + [(2, 2, 1, "pipe", "+y", CU)])
    boiler = [(1, 0, 1, "grate", "+y", ST), (1, 1, 1, "vessel", "+y", CU)]
    e["steam: pot on piston"] = build(boiler + [(2, 1, 1, "piston", "+x", CU), (3, 1, 1, "hammer", "-y", ST)])
    e["steam: inlet valve"] = build(boiler + [(2, 1, 1, "valve", "+x", CU), (3, 1, 1, "piston", "+x", CU), (4, 1, 1, "hammer", "-y", ST)])
    e["steam: both valves"] = build(boiler + [(2, 1, 1, "valve", "+x", CU), (3, 1, 1, "piston", "+x", CU), (4, 1, 1, "hammer", "-y", ST), (3, 2, 1, "valve", "+y", CU)])
    e["flame: bare"] = build([(1, 0, 1, "grate", "+y", ST), (2, 0, 1, "piston", "+x", CU), (3, 0, 1, "hammer", "-y")])
    e["flame: valve"] = build([(1, 0, 1, "grate", "+y", ST), (2, 0, 1, "valve", "+x", CU), (3, 0, 1, "piston", "+x", CU), (4, 0, 1, "hammer", "-y")])
    e["flame: two valves"] = build([(1, 0, 1, "grate", "+y", ST), (2, 0, 1, "valve", "+x", CU), (3, 0, 1, "piston", "+x", CU), (3, 1, 1, "valve", "+y", CU), (4, 0, 1, "hammer", "-y")])
    e["flame: valve, geared by crank"] = build([(1, 1, 1, "grate", "+y", ST), (1, 0, 1, "beam", "+y", ST), (2, 1, 1, "valve", "+x", CU), (3, 1, 1, "piston", "+x", CU), (4, 1, 1, "crank", "+x", FE), (3, 2, 1, "valve", "+y", CU),
                    (4, 0, 1, "beam", "+y"), (4, 1, 2, "wheel", "+z", FE), (4, 1, 3, "blade", "+z", FE), (4, 0, 2, "beam", "+y")])
    eng = boiler + [(2, 1, 1, "valve", "+x", CU), (3, 1, 1, "piston", "+x", CU), (4, 1, 1, "crank", "+x", FE), (3, 2, 1, "valve", "+y", CU),
                    (4, 1, 2, "wheel", "+z", FE), (3, 1, 2, "beam", "+x"), (4, 0, 1, "beam", "+y"), (4, 0, 2, "beam", "+y")]
    e["steam engine, winch"] = build(eng + [(4, 1, 3, "drum", "+z")])
    e["steam engine, 2 fires"] = build(eng + [(4, 1, 3, "drum", "+z"), (0, 1, 1, "grate", "+y", ST), (1, 1, 0, "grate", "+y", ST), (1, 0, 0, "beam", "+y", ST), (0, 0, 1, "beam", "+y", ST)])
    return e
