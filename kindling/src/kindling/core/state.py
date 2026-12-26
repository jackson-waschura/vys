"""The whole world as one pytree. Sizes are fixed at the start; nothing grows while running.

C cells, S sites, M materials, D designs, Q people. Unused rows have alive == False (or id -1).
Floats are float32, ids int32. The OWNER of a block of fields is the only system that writes it,
except where a field says "add".
"""
import jax.numpy as jnp
from . import config as K
from .names import N_PROPS
from .struct import struct


@struct
class Causes:                 # scalars; the dozen numbers a planet grows from. OWNER planet, god
    seed: jnp.ndarray         # int32
    tilt: jnp.ndarray         # degrees 0..60
    ecc: jnp.ndarray          # orbit eccentricity 0..0.5
    year_scale: jnp.ndarray   # climate years per calendar year is 1/year_scale: 1 = normal, 20 = decades-long seasons
    sun: jnp.ndarray          # brightness, 1 = Earth-like
    uv: jnp.ndarray           # dangerous light 0..1 (weak magnetic field, angry star)
    day_hours: jnp.ndarray    # 6..200
    gravity: jnp.ndarray      # m/s2, 3..20
    air: jnp.ndarray          # density at sea level kg/m3, 0.3..4
    water: jnp.ndarray        # fraction of surface under sea 0.1..0.85
    tectonics: jnp.ndarray    # 0 dead .. 1 violent
    metal: jnp.ndarray        # how ore-rich the crust is 0..1


@struct
class Land:                   # OWNER planet (init), nature (step), god (edits)
    height: jnp.ndarray       # [C] m above sea level; negative = seabed
    plate: jnp.ndarray        # [C] int32 crust plate id
    stress: jnp.ndarray       # [C] 0..1 builds up until a quake releases it
    ore: jnp.ndarray          # [C, N_MINERAL] kt still in reach
    down: jnp.ndarray         # [C] int32 cell that water flows to next (self = sink)
    soil: jnp.ndarray         # [C] fertility 0..1


@struct
class Sky:                    # OWNER nature
    temp: jnp.ndarray         # [C] C, weekly mean
    rain: jnp.ndarray         # [C] mm this week
    snow: jnp.ndarray         # [C] mm water-equivalent lying
    ice: jnp.ndarray          # [C] 0..1 frozen share of rivers, lakes, sea
    wind: jnp.ndarray         # [C] m/s
    uv: jnp.ndarray           # [C] 0..1 danger of being outdoors by day
    ash: jnp.ndarray          # [C] 0..1 smoke, ash and dust aloft (add: economy smoke, god)


@struct
class Water:                  # OWNER nature
    flow: jnp.ndarray         # [C] m3/s through the cell's river
    speed: jnp.ndarray        # [C] m/s usable river speed (0 when frozen or dry)
    moist: jnp.ndarray        # [C] soil moisture 0..1
    lake: jnp.ndarray         # [C] m of standing water


@struct
class Life:                   # OWNER nature
    forest: jnp.ndarray       # [C] 0..1 cover
    game: jnp.ndarray         # [C] 0..1 wild food and animals
    farm: jnp.ndarray         # [C] 0..1 share under crops (add: economy)
    crop: jnp.ndarray         # [C] 0..1 growth of standing crop
    dirt: jnp.ndarray         # [C] 0..1 pollution of soil and water (add: economy)
    plague: jnp.ndarray       # [S] 0..1 sickness level at a site (add: god)


@struct
class Mats:                   # OWNER materials
    alive: jnp.ndarray        # [M] bool, slot in use
    props: jnp.ndarray        # [M, N_PROPS]
    src: jnp.ndarray          # [M, 3] int32: material a, material b (-1 none), process index
    found: jnp.ndarray        # [M] int32 step first made (0 for raw)


@struct
class Design:                 # a machine blueprint; arrays may carry leading batch dims
    part: jnp.ndarray         # [..., 6, 5, 4] int32 index into PARTS
    orient: jnp.ndarray       # [..., 6, 5, 4] int32 index into ORIENTS
    mat: jnp.ndarray          # [..., 6, 5, 4] int32 material slot


@struct
class Profile:                # what the workshop measured; leading batch dims as Design
    effect: jnp.ndarray       # [..., N_PROBES, N_EFFECTS] >= 0
    temp: jnp.ndarray         # [..., N_PROBES] hottest charge reached, C
    fuel: jnp.ndarray         # [..., N_PROBES] kg/week burned
    crew: jnp.ndarray         # [...] people needed (0..8)
    mass: jnp.ndarray         # [..., N_MATS] kg of each material to build it
    life: jnp.ndarray         # [...] expected weeks until it wears out (1..5000)
    burst: jnp.ndarray        # [...] weekly chance of a dangerous failure 0..1
    power: jnp.ndarray        # [..., N_PROBES] W of mechanical power turning inside
    omega: jnp.ndarray        # [..., 6, 5, 4] rad/s signed at each block in its best probe (animation)
    ok: jnp.ndarray           # [...] bool: holds together and does something


@struct
class Library:                # OWNER invent
    alive: jnp.ndarray        # [D] bool
    design: Design            # [D, ...]
    prof: Profile             # [D, ...]
    parent: jnp.ndarray       # [D, 2] int32 design ids it came from, -1 none
    maker: jnp.ndarray        # [D] int32 person row of the inventor at the time
    maker_uid: jnp.ndarray    # [D] int32
    site: jnp.ndarray         # [D] int32 where
    step: jnp.ndarray         # [D] int32 when
    knowers: jnp.ndarray      # [D] int32 living people who understand it


@struct
class People:                 # OWNER people, except leader/plan/trust (lead), know (invent), job (lead)
    alive: jnp.ndarray        # [Q] bool
    uid: jnp.ndarray          # [Q] int32 unique for all time (rows are reused)
    born: jnp.ndarray         # [Q] int32 step
    site: jnp.ndarray         # [Q] int32 home site
    job: jnp.ndarray          # [Q] int32 JOBS
    health: jnp.ndarray       # [Q] 0..1
    temper: jnp.ndarray       # [Q, 8] -1..1 inherited with mutation
    skill: jnp.ndarray        # [Q, N_JOBS] 0..1
    know: jnp.ndarray         # [Q, KNOW_WORDS] uint32 bitset of designs understood
    folk: jnp.ndarray         # [Q] 0..1 hue on a ring: inherited lineage colour
    mum: jnp.ndarray          # [Q] int32 uid of a parent, -1 founder
    leader: jnp.ndarray       # [Q] int32 person ROW followed, -1 none. No cycles.
    trust: jnp.ndarray        # [Q] 0..1 in their leader
    plan: jnp.ndarray         # [Q, N_PLAN] labour split this person would order (sums to 1)
    rank: jnp.ndarray         # [Q] int32 people below them in the tree, all levels
    root: jnp.ndarray         # [Q] int32 row of the top of their tree (self if none)
    fame: jnp.ndarray         # [Q] how much history they have touched (watcher reads, anyone may add)


@struct
class Sites:                  # OWNER economy, except pop/food_need (people)
    alive: jnp.ndarray        # [S] bool
    cell: jnp.ndarray         # [S] int32
    uid: jnp.ndarray          # [S] int32 unique for all time; names derive from it
    founded: jnp.ndarray      # [S] int32 step
    pop: jnp.ndarray          # [S] int32
    head: jnp.ndarray         # [S] int32 person row with the most say here, -1 (OWNER lead)
    stock: jnp.ndarray        # [S, M] t of each material in store
    house: jnp.ndarray        # [S] people sheltered
    warm: jnp.ndarray         # [S] 0..1 share of heating need met last step
    fed: jnp.ndarray          # [S] 0..1 share of food need met last step
    labour: jnp.ndarray       # [S, N_JOBS] effective worker-weeks this step (OWNER people)
    machine: jnp.ndarray      # [S, 6] int32 design id, -1 empty
    count: jnp.ndarray        # [S, 6] how many copies
    wear: jnp.ndarray         # [S, 6] 0 new .. 1 dead
    output: jnp.ndarray       # [S, N_EFFECTS] machine effect actually delivered last step
    want: jnp.ndarray         # [S, N_EFFECTS] 0..1 how much more of each effect would help
    value: jnp.ndarray        # [S, M] local worth of a tonne, 0..
    link: jnp.ndarray         # [S, 6] int32 neighbour site, -1
    cost: jnp.ndarray         # [S, 6] weeks to carry a load there
    path: jnp.ndarray         # [S, 6, 24] int32 cells along the way, -1 padded
    traded: jnp.ndarray       # [S, 6] t/week sent along each link, smoothed


@struct
class Learn:                  # OWNER lead / invent. Network weights and running statistics.
    lead: dict
    invent: dict


@struct
class Events:                 # ring for one step; the recorder drains it. Append with core.events.emit
    kind: jnp.ndarray         # [16] int32 EVENTS
    cell: jnp.ndarray         # [16] int32
    a: jnp.ndarray            # [16] int32 main subject: person uid, design id, site uid (see core/events.py)
    b: jnp.ndarray            # [16] int32 second subject, -1
    mag: jnp.ndarray          # [16] float
    n: jnp.ndarray            # int32 used


@struct
class World:
    step: jnp.ndarray         # int32 weeks since the start
    key: jnp.ndarray          # planet's base PRNG key (constant)
    causes: Causes
    land: Land
    sky: Sky
    water: Water
    life: Life
    road: jnp.ndarray         # [C] 0..1 road quality. OWNER economy
    mats: Mats
    lib: Library
    ppl: People
    sites: Sites
    learn: Learn
    ev: Events
    next_uid: jnp.ndarray     # int32 next person uid
    next_site_uid: jnp.ndarray


def empty_design(*batch):
    z = jnp.zeros((*batch, *K.DESIGN_SHAPE), jnp.int32)
    return Design(z, z, z)


def empty_profile(*b):
    f = lambda *s: jnp.zeros((*b, *s), jnp.float32)
    return Profile(f(K.N_PROBES, K.N_EFFECTS), f(K.N_PROBES), f(K.N_PROBES), f(), f(K.N_MATS), f(), f(),
                   f(K.N_PROBES), f(*K.DESIGN_SHAPE), jnp.zeros(b, bool))


def empty_world(cfg: K.Cfg, key) -> World:
    """All zeros with ids at -1. Each system's `init` fills in its own part."""
    C, S, D, Q, M = cfg.n_cells, cfg.max_sites, cfg.max_designs, cfg.max_people, K.N_MATS
    f = lambda *s: jnp.zeros(s, jnp.float32)
    i = lambda *s: jnp.zeros(s, jnp.int32)
    n = lambda *s: jnp.full(s, -1, jnp.int32)
    b = lambda *s: jnp.zeros(s, bool)
    c = lambda x: jnp.float32(x)
    ev = K.EVENTS_PER_STEP
    return World(
        step=jnp.int32(0), key=key,
        causes=Causes(jnp.int32(0), c(23), c(.02), c(1), c(1), c(.1), c(24), c(9.8), c(1.2), c(.6), c(.4), c(.5)),
        land=Land(f(C), i(C), f(C), f(C, K.N_MINERAL), jnp.arange(C, dtype=jnp.int32), f(C)),
        sky=Sky(*[f(C) for _ in range(7)]), water=Water(*[f(C) for _ in range(4)]),
        life=Life(f(C), f(C), f(C), f(C), f(C), f(S)), road=f(C),
        mats=Mats(b(M), f(M, N_PROPS), n(M, 3), i(M)),
        lib=Library(b(D), empty_design(D), empty_profile(D), n(D, 2), n(D), n(D), n(D), i(D), i(D)),
        ppl=People(b(Q), n(Q), i(Q), n(Q), i(Q), f(Q), f(Q, K.N_TEMPER), f(Q, K.N_JOBS),
                   jnp.zeros((Q, K.KNOW_WORDS), jnp.uint32), f(Q), n(Q), n(Q), f(Q),
                   jnp.full((Q, K.N_PLAN), 1 / K.N_PLAN, jnp.float32), i(Q), jnp.arange(Q, dtype=jnp.int32), f(Q)),
        sites=Sites(b(S), n(S), n(S), i(S), i(S), n(S), f(S, M), f(S), f(S), f(S), f(S, K.N_JOBS),
                    n(S, 6), f(S, 6), f(S, 6), f(S, K.N_EFFECTS), f(S, K.N_EFFECTS), f(S, M),
                    n(S, 6), f(S, 6), n(S, 6, 24), f(S, 6)),
        learn=Learn({}, {}), ev=Events(i(ev), n(ev), n(ev), n(ev), f(ev), jnp.int32(0)),
        next_uid=jnp.int32(0), next_site_uid=jnp.int32(0))
