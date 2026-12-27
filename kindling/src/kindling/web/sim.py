"""The simulation as a WebAssembly module: which functions go in, and what JavaScript has to know about them.

`simulation(cfg)` finds the rules: `kindling.world` when it is there and can be traced, otherwise the packages chained in
the order of docs/CONTRACTS.md, leaving out the ones not written yet. Everything the recorder does on the device
(`history.observe`: notes every week, one quantised frame a season) is compiled from the same source, so a history made in
a browser has the same form as a recorded one.
"""
import dataclasses
import hashlib
import importlib
import inspect
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K
from ..core import names as I
from ..core.config import Cfg
from ..core.grid import make_grid
from ..core.state import empty_design, empty_world
from . import build

# One planet for a phone: 6144 cells, 2048 people, 96 settlements, 96 machine designs.
PHONE = Cfg(32, 2048, 96, 96, 32, 4)
TIERS = {**K.TIERS, "phone": PHONE}
STEPS = ["nature", "people", "economy", "lead", "invent"]
INITS = ["planet", "materials", "nature", "people", "economy", "lead", "invent"]


def _packages(names, what):
    out = []
    for n in names:
        f = getattr(importlib.import_module(f"kindling.{n}"), what, None)
        if f:
            out.append((n, f))
    return out


def by_name(fn, **have):
    """Call fn with whichever of our values its parameters ask for."""
    alias = {"world": "w", "grid": "g"}
    ps = inspect.signature(fn).parameters.values()
    return fn(*[have[alias.get(p.name, p.name)] for p in ps if alias.get(p.name, p.name) in have and p.kind != p.KEYWORD_ONLY])


def simulation(cfg, whole=True):
    """dict(source, packages, create(seed, causes) -> World, step(w) -> World)."""
    from .. import planet, world
    from ..core import events
    g = make_grid(cfg.n_face)
    inits, steps = _packages(INITS, "init"), _packages(STEPS, "step")

    def create(seed, causes):
        w = empty_world(cfg, planet.planet_key(seed)).replace(causes=causes)
        for _, f in inits:
            w = f(w, cfg, g)
        return w

    def step(w):
        key = jax.random.fold_in(w.key, w.step)
        w = w.replace(ev=events.clear(w.ev))
        for i, (_, f) in enumerate(steps):
            w = f(w, cfg, g, jax.random.fold_in(key, i))
        return w.replace(step=w.step + 1)
    out = dict(source="packages in turn", packages=[n for n, _ in steps], create=create, step=step)
    if whole and hasattr(world, "step"):
        out.update(source="kindling.world", step=lambda w: by_name(world.step, w=w, cfg=cfg, g=g, key=jax.random.fold_in(w.key, w.step)))
        if hasattr(world, "create"):
            f = lambda seed, causes: by_name(world.create, cfg=cfg, seed=seed, causes=causes)
            try:
                jax.eval_shape(f, jnp.int32(1), _causes())
                out["create"] = f
            except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError) as e:
                print(f"web: world.create cannot be traced ({type(e).__name__}); chaining the packages' init instead")
    return out


def _causes():
    return jax.eval_shape(lambda: empty_world(K.TIERS["test"], jax.random.PRNGKey(0)).causes)


def module(cfg, whole=True):
    """(WebModule with every entry point, meta for the layout file)."""
    from .. import planet
    from ..economy import blend, market, needs, roles  # noqa: F401  their constants must not be made while tracing
    from ..history import observe as O
    from ..history.ways import ways
    from ..lead import tree  # noqa: F401
    from ..people import kill
    from ..planet import reroute
    sim = simulation(cfg, whole)
    g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))
    area = jnp.asarray(g.area)
    m = build.WebModule()
    i32 = jax.ShapeDtypeStruct((), jnp.int32)
    w_like = jax.eval_shape(sim["create"], i32, _causes())
    # weak types would make a second world look different from the first
    w_like = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), w_like)
    m.state("w", w_like)
    m.state("eye", jax.eval_shape(lambda w: O.new_eye(w, cfg), w_like))

    def create(seed, causes):
        w = sim["create"](seed, causes)
        eye = O.new_eye(w, cfg)
        return w, eye

    def step(w, eye):
        w2 = jax.tree.map(lambda a, b: a if jnp.issubdtype(b.dtype, jax.dtypes.prng_key) else jnp.asarray(a, b.dtype), sim["step"](w), w)
        eye, notes = O.observe(w, w2, eye)
        return w2, eye, notes
    m.entry("causes", lambda seed: planet.causes_from_seed(seed), args=dict(seed=i32), outs="causes", cold=True)
    m.entry("create", create, args=dict(seed=i32, causes=_causes()), writes=["w", "eye"], cold=True)
    m.entry("step", step, reads=["w", "eye"], writes=["w", "eye"], outs="notes")
    m.entry("look", lambda w, eye: O.observe(w, w, eye), reads=["w", "eye"], writes=["eye"], outs="notes")
    m.entry("frame", lambda w, eye: O.snap(w, eye, area, ways(w, cfg, g)), reads=["w", "eye"], writes=["eye"], outs="frame")
    # as history.Recorder does it: the size of the rivers comes from the planet's weather run ahead without people, when the
    # planet is made (then `bed`) and again when a god changes its climate
    m.entry("rain", lambda w, eye: eye.replace(runoff=O.climate_runoff(w, cfg)), reads=["w", "eye"], writes=["eye"])
    m.entry("bed", lambda w, eye: eye.replace(river_ref=O.bed(w, eye.runoff)), reads=["w", "eye"], writes=["eye"], cold=True)

    # what god actions (viewer/sim/god.js) ask the simulation's own code to do
    flags = jax.ShapeDtypeStruct((cfg.max_people,), bool)
    m.entry("kill", lambda w, who: kill(w, who, "accident"), reads=["w"], writes=["w"], args=dict(who=flags), cold=True)
    m.entry("reroute", lambda w: w.replace(land=w.land.replace(down=reroute(w.land, g).down)), reads=["w"], writes=["w"], cold=True)

    def lore(w):
        from ..nature.hazard import strength_of
        return dict(strength=strength_of(w.causes.seed, cfg.n_cells), habits=planet.mineral_habits(w))
    m.entry("grid", lambda: {k: jnp.asarray(getattr(g, k)) for k in ("xyz", "area", "nbr", "dist")}, outs="grid", cold=True)
    m.entry("lore", lore, reads=["w"], outs="lore", cold=True)
    workshop = importlib.import_module("kindling.workshop")
    if hasattr(workshop, "evaluate"):
        d = jax.eval_shape(empty_design)
        m.entry("measure", lambda w, design: workshop.evaluate(design, w.mats, w.causes), reads=["w"], args=dict(design=d), outs="measured")
    return m, meta(cfg, sim)


def fingerprint():
    """Changes whenever the source that goes into the module does."""
    root = Path(__file__).parent.parent
    h = hashlib.sha256()
    for d in ("core", "web", "world", "history", *INITS, "workshop", "god"):
        for f in sorted(f for f in (root / d).glob("**/*") if f.suffix in (".py", ".npz")):
            h.update(f.relative_to(root).as_posix().encode() + f.read_bytes())
    return h.hexdigest()[:16]


BUILT_FROM = fingerprint()        # taken before the packages are read, so an edit during a build shows up as out of date


def meta(cfg, sim):
    """Every table the JavaScript side needs, taken from the Python source so that nothing is written down twice."""
    from ..god import spec
    from ..history import book, names, observe as O
    from ..people import graves
    from ..workshop import words as bench
    from ..workshop.physics import UNIT
    from ..planet import HABIT_NAMES
    from ..planet.causes import LIMITS
    from ..core.names import EV, J, T
    acts = spec.catalogue()
    for a in acts:
        for p in a["params"]:
            p["whole"] = isinstance(spec.ACTIONS[a["type"]][1][p["name"]][1], int)
    return dict(
        cfg=dataclasses.asdict(cfg), source=sim["source"], packages=sim["packages"], fingerprint=BUILT_FROM,
        limits={k: list(v) for k, v in LIMITS.items()}, acts=acts, no_place=sorted(spec.NO_PLACE), cell_optional=sorted(spec.CELL_OPTIONAL),
        names=dict(jobs=I.JOBS, plan=I.PLAN, events=I.EVENTS, parts=I.PARTS, orients=I.ORIENTS, effects=I.EFFECTS, temper=I.TEMPERS,
                   props=I.PROPS, processes=I.PROCESSES, acts=spec.KINDS),
        fields=[dict(name=n, lo=lo, hi=hi, log=log) for n, lo, hi, log in O.FIELDS], site_fields=O.SITE_FIELDS,
        person_fields=O.PERSON_FIELDS, steps_per_frame=O.SEASON, steps_per_year=K.STEPS_PER_YEAR, radius_km=K.RADIUS_KM,
        events_per_step=K.EVENTS_PER_STEP, n_mats=K.N_MATS, habits=list(HABIT_NAMES), graves=dict(fresh=np.asarray(graves.FRESH).tolist(), left=int(graves.LEFT)),
        workshop=dict(does=bench.DOES, where=bench.WHERE, count=bench.COUNT, unit=UNIT.tolist()),
        ev=EV, jobs=J, tempers=T,
        book=dict(weight=book._WEIGHT, makes=book._MAKES, made=book._MADE, worth=book.WORTH.tolist(), moves=book._MOVES, within_week=book._WITHIN_WEEK, ordinal=book._ORDINAL, living=book.LIVING,
                  person_site=sorted(book._PERSON_SITE), roots=sorted(book._ROOTS), actor_b=sorted(book._ACTOR_B), design_person=sorted(book._DESIGN_PERSON),
                  design_site=sorted(book._DESIGN_SITE), site=sorted(book._SITE), nature=sorted(book._NATURE)),
        words=dict(styles=names._STYLES, avoid=names._AVOID, vowels="".join(sorted(names._VOWEL))))


def make(cfg, path, whole=True, names=False):
    m, info = module(cfg, whole)
    return m, m.build(path, names=names, meta=info)
