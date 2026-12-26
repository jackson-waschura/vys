"""Every enumerated index in the simulation. Append only; the viewer relies on the order."""

# --- material properties: w.mats.props[m, p] ---
PROPS = ["density",    # kg/m3
         "strength",   # MPa a part made of it can carry
         "toughness",  # 0 brittle .. 1 tough (impact, quakes)
         "hardness",   # 0..10; crushes and cuts anything softer
         "melt",       # deg C
         "ignite",     # deg C, 9999 = does not burn
         "energy",     # MJ/kg released by burning, 0 if it does not
         "conduct",    # heat conduction 0..1
         "fibrous",    # 0..1, can be spun, woven, roped
         "toxic",      # 0..1
         "food",       # person-weeks per kg
         "tight"]      # 0..1, holds fluid under pressure
P = {n: i for i, n in enumerate(PROPS)}
N_PROPS = len(PROPS)

PROCESSES = ["heat", "crush", "mix", "burn", "spin", "press", "ferment"]

# --- machine parts: design.part ---
PARTS = ["empty",
         "beam",     # carries load, joins blocks
         "plate",    # wall; seals, shelters, conducts heat
         "shaft",    # passes rotation along its axis
         "wheel",    # large radius on a shaft; flywheel, rolls on ground
         "gear",     # meshes with the gear beside it; big radius
         "pinion",   # small-radius gear
         "crank",    # rotation <-> back-and-forth along `orient`
         "paddle",   # moving water or air pushes it round
         "handle",   # crew turn or push it
         "hammer",   # driven back and forth, strikes what is under it (crush, press)
         "blade",    # driven, cuts
         "stone",    # turning grindstone (crush fine, spin)
         "screw",    # turning, lifts water or loose material along its axis
         "drum",     # turning, winds rope: hauls loads
         "vessel",   # holds water / charge, can be heated, pressurised, burst
         "pipe",     # passes fluid along its axis
         "valve",    # one-way fluid passage along `orient`
         "piston",   # pressure <-> back-and-forth; also a bellows
         "grate",    # burns fuel, heats neighbours; air makes it hotter
         "weight",   # raised and dropped: stores energy
         "spring"]   # stores and returns motion
PART = {n: i for i, n in enumerate(PARTS)}
N_PARTS = len(PARTS)
ORIENTS = ["+x", "-x", "+y", "-y", "+z", "-z"]

# --- what a machine does to the world: profile.effect[probe, e] ---
EFFECTS = ["crush",  # t/week broken fine (grain -> more food, ore -> workable)
           "cut",    # t/week cut (wood, stone, harvest)
           "lift",   # thousand m3-metres of water raised per week (irrigation, draining)
           "warm",   # kW of heat delivered to rooms
           "smelt",  # t/week of charge brought to profile.temp
           "haul",   # kW of pull (transport, hoisting)
           "press",  # t/week shaped
           "spin"]   # t/week of fibre spun
E = {n: i for i, n in enumerate(EFFECTS)}

# Fixed test conditions. (water speed m/s, wind m/s, air temp C)
PROBES = [(0.0, 1.0, 15.0), (1.0, 1.0, 15.0), (2.5, 1.0, 15.0), (0.0, 7.0, 15.0),
          (0.0, 14.0, 15.0), (1.0, 7.0, 15.0), (0.0, 1.0, -20.0), (0.0, 7.0, -20.0)]

JOBS = ["rest", "farm", "forage", "wood", "mine", "haul", "build", "work", "invent", "fight"]
J = {n: i for i, n in enumerate(JOBS)}
# What a leader divides labour between. `make` = crew machines.
PLAN = ["food", "fuel", "build", "mine", "make", "invent", "trade", "raid"]
PL = {n: i for i, n in enumerate(PLAN)}
TEMPERS = ["curious", "bold", "greedy", "loyal", "patient", "harsh", "wander", "teach"]
T = {n: i for i, n in enumerate(TEMPERS)}

EVENTS = ["none", "first_people", "site_founded", "site_abandoned", "invention", "first_of_kind",
          "machine_built", "machine_burst", "machine_worn_out", "knowhow_lost", "famine", "cold_deaths",
          "epidemic", "quake", "eruption", "flood", "drought", "freeze", "fire", "leader_rises",
          "leader_dies", "split", "merge", "raid", "conquest", "mine_dry", "trade_opened",
          "new_material", "pop_record", "god_act", "meteor", "collapse"]
EV = {n: i for i, n in enumerate(EVENTS)}
