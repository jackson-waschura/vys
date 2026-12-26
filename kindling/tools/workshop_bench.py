"""One bench for every machine-physics engine. It uses only the published contract (Design in, Profile out).

  PYTHONPATH=experiments:src nice python tools/workshop_bench.py ENGINE machines|cheat|speed|search|all [--evals N] [--seed N] [--out DIR]

ENGINE: a, b, c (experiments/workshop_*) or main (kindling.workshop). Results go to DIR/ENGINE_<test>.json.

What is neutral about it
 - Machines are described from the comments in names.PARTS. Where the contract leaves a convention open (which end of a
   piston the rod is on, ...) every reading is tried and an engine is credited with its best.
 - Useful work is turned back into watts with each engine's own published work per tonne, so an engine cannot look good
   by calling a tonne cheap.
 - Energy limits come from outside the engine: 76 W a person, the moving water and air crossing the bench, the fuel burned.
 - Search uses one pool of blind changes (the three teams' operators merged) and the same number of evaluations.
 - "Depth" is measured by taking blocks out: a block counts only if the machine loses 10% or more without it.
"""
import argparse
import importlib
import json
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "experiments")]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(ROOT, ".jax_cache"))
import jax
import jax.numpy as jnp
import numpy as np
from kindling.core.config import DESIGN_SHAPE, N_BLOCKS
from kindling.core.names import E, EFFECTS, P, PART, PARTS, PROBES
from kindling.core.state import Design, empty_design
from kindling.workshop import testbed as T

MODULE = dict(a="workshop_a", b="workshop_b", c="workshop_c", main="kindling.workshop")
WEEK = 604800.
# J per tonne of crush, cut, press, spin; hours are the seconds an engine takes a working week to have; block edge in m
WORK = dict(a=(5e7, 6e7, 4e7, 6e8, WEEK, 1.), b=(6e7, 1.5e7, 4e7, 3e8, 216000., 1.), c=(5.4e7, 2e7, 2.5e7, 1.5e9, WEEK, .6),
            main=(5e7, 1.2e7, 4e7, 6e8, WEEK, 1.))
MECH = [E[n] for n in ("crush", "cut", "lift", "haul", "press", "spin")]
STILL, SLOW, FAST, BREEZE, GALE, FROST = 0, 1, 2, 3, 4, 6
PR = np.array(PROBES, np.float32)


def watts(name, eff, g=9.8, hours=None):
    """[..., probe, effect] W of useful work from published units. hours [..., probe]: seconds run in a week, where an
    engine lets that depend on what drives the machine; otherwise its constant."""
    crush, cut, press, spin, sec, _ = WORK[name]
    sec = sec if hours is None else hours[..., None]
    k = np.zeros(8, np.float32)
    k[[E["crush"], E["cut"], E["press"], E["spin"]]] = [crush, cut, press, spin]
    return eff * ((k + 1e6 * g * (np.arange(8) == E["lift"])) / sec + 1000. * (np.arange(8) == E["haul"]))


def engine(name):
    return importlib.import_module(MODULE[name])


def runner(name):
    """(design, mats, causes) -> (Profile, seconds run in a week [probe])"""
    X = engine(name)
    if name != "main":
        return lambda d, ms, cs: (X.evaluate(d, ms, cs), jnp.full(8, WORK[name][4], jnp.float32))

    def run(d, ms, cs):
        p, info = X.measure(d, ms, cs)
        return p, info["hours"]
    return run


# ------------------------------------------------------------------------------------------------ hand-built machines
def flip(design, *parts):
    """The same machine with the named parts turned end for end."""
    m = np.isin(np.asarray(design.part), [PART[p] for p in parts])
    return design.replace(orient=jnp.where(m, design.orient ^ 1, design.orient))


def stack(ds):
    return jax.tree.map(lambda *x: jnp.stack(x), *ds)


def machines():
    B = T.build
    m = {}
    m["nothing"] = [B("2 0 1 beam +y")]
    m["hammer alone"] = [B("2 0 1 hammer -y granite")]
    m["hand hammer"] = [B("2 0 1 hammer -y granite", "2 1 1 handle -y")]
    m["hand mill"] = [B("2 0 1 stone +y granite", "3 0 1 handle -x"), B("2 0 1 stone +y granite", "2 1 1 handle -y"),
                      B("2 0 1 stone +y granite", "3 0 1 handle -x", "1 0 1 beam +y")]
    m["hand saw"] = [B("2 0 1 blade +x iron", "3 0 1 handle -x"), B("2 0 1 blade +z iron", "2 0 2 handle -z")]
    m["hand winch"] = [B("2 0 1 drum +z", "3 0 1 handle -x", "2 0 0 beam +y"), B("2 0 1 drum +z", "2 0 2 handle -z", "2 0 0 beam +y")]
    wheel = ["2 0 0 paddle +z", "2 1 0 wheel +z", "2 0 1 beam +y"]
    trip = wheel + ["2 1 1 shaft +z", "2 1 2 crank +y iron", "2 0 2 hammer -y granite", "2 0 3 beam +y", "2 1 3 beam +y"]
    m["wheel, crank, hammer"] = [B(*trip), B(*wheel, "2 1 1 crank +x iron", "3 1 1 hammer +x granite", "3 0 1 beam +y"),
                                 B(*wheel, "2 1 1 shaft +z", "2 1 2 crank +y iron", "2 2 2 hammer +y granite", "2 0 2 beam +y")]
    m["same without crank"] = [B(*[b for b in trip if "crank" not in b]), B(*wheel, "3 1 1 hammer +x granite", "3 0 1 beam +y")]
    m["water mill"] = [B(*wheel, "2 1 1 shaft +z", "2 1 2 stone +z granite", "2 0 2 beam +y"),
                       B("2 0 1 paddle +y", "2 1 1 stone +y granite", "2 0 0 beam +y", "2 1 0 beam +y")]
    m["water mill, geared up"] = [B(*wheel, "2 1 1 gear +z", "2 2 1 pinion +z", "2 2 2 stone +z granite", "2 0 2 beam +y", "2 1 2 beam +y"),
                                  B(*wheel, "2 1 1 gear +z", "2 2 1 pinion +y", "2 3 1 stone +y granite", "2 2 0 beam +y")]
    m["water saw"] = [B(*wheel, "2 1 1 shaft +z", "2 1 2 blade +z iron", "2 0 2 beam +y")]
    m["water saw, geared up"] = [B(*wheel, "2 1 1 gear +z", "2 2 1 pinion +z", "2 2 2 blade +z iron", "2 0 2 beam +y", "2 1 2 beam +y")]
    sails = ["1 3 1 wheel +x", "1 4 1 paddle +x", "1 2 1 paddle +x", "1 3 0 paddle +x", "1 3 2 paddle +x"]
    post = ["2 0 1 beam +y", "2 1 1 beam +y"]
    m["windmill, direct"] = [B(*sails, *post, "2 2 1 beam +y", "2 3 1 stone +x granite")]
    m["windmill, geared"] = [B(*sails, *post, "2 3 1 gear +x", "2 2 1 pinion +x", "3 2 1 stone +x granite", "3 1 1 beam +y"),
                             B(*sails, "2 3 1 gear +x", "2 2 1 pinion +y", "2 1 1 shaft +y", "2 0 1 stone +y granite", "3 1 1 beam +y", "3 0 1 beam +y"),
                             B(*sails, *post, "2 3 1 gear +x", "2 3 2 pinion +y", "2 2 2 stone +y granite", "2 2 1 beam +y"),
                             B(*sails, *post, "2 3 1 pinion +x", "3 3 1 gear +y", "3 2 1 stone +y granite", "2 2 1 beam +y")]
    m["windmill behind a wall"] = [B(*sails, *post, "2 2 1 beam +y", "2 3 1 stone +x granite", "0 3 1 plate +x", "0 4 1 plate +x",
                                     "0 2 1 plate +x", "0 3 0 plate +x", "0 3 2 plate +x")]
    m["hand screw pump"] = [B("2 0 1 screw +y", "2 1 1 screw +y", "2 2 1 handle -y", "3 0 1 beam +y"), B("2 0 1 screw +y", "2 1 1 handle -y"),
                            B("2 0 1 screw +y", "2 1 1 screw +y", "2 2 1 wheel +y", "3 2 1 handle -x", "3 1 1 beam +y")]
    m["river screw pump"] = [B("1 0 1 paddle +y", "1 1 1 gear +y", "2 1 1 gear +y", "2 0 1 screw +y", "0 0 1 plate +x"),
                             B(*wheel, "2 1 1 gear +z", "2 2 1 gear +y", "2 3 1 beam +y"), B("2 0 1 paddle +y", "2 1 1 screw +y"),
                             B("2 0 1 paddle +z", "2 0 2 gear +z", "2 0 3 gear +y", "2 1 3 screw +y"),
                             B(*wheel, "2 1 1 gear +z", "3 1 1 gear +y", "3 0 1 screw +y"), B("2 0 1 paddle +y", "2 1 1 gear +y", "3 1 1 pinion +y", "3 0 1 screw +y"),
                             B(*wheel, "2 1 1 gear +z", "2 1 2 gear +y", "2 0 2 screw +y")]
    valves = ["2 0 1 valve +y copper", "2 1 1 piston +x copper", "3 1 1 handle -x", "2 2 1 valve +y copper"]
    m["hand piston pump"] = [B(*valves), B(*valves, "2 3 1 pipe +y copper"), B("2 0 1 valve +y copper", "2 1 1 piston +y copper", "2 2 1 handle -y", "3 1 1 valve +x copper", "4 1 1 pipe +y copper")]
    fire = ["2 0 1 grate +y granite"]
    walls = ["1 0 1 plate +x fired clay", "3 0 1 plate +x fired clay", "2 0 0 plate +z fired clay"]
    m["campfire"] = [B(*fire)]
    m["walled fire"] = [B(*fire, *walls), B(*fire, *walls, "2 1 1 vessel +y fired clay")]
    m["bellows furnace"] = [B(*fire, *walls, "2 0 2 piston +z fired clay", "2 0 3 handle -z"),
                            B(*fire, *walls, "2 0 2 piston +z fired clay", "2 0 3 handle -z", "2 1 1 vessel +y fired clay")]
    m["bellows furnace, valve"] = [B(*fire, *walls, "2 0 2 piston +z fired clay", "2 0 3 handle -z", "2 1 2 valve -y fired clay"),
                                   B(*fire, *walls, "2 0 2 piston +z fired clay", "2 0 3 handle -z", "2 1 2 valve -y fired clay", "2 1 1 vessel +y fired clay")]
    m["bellows furnace, coal"] = [B(*fire, *walls, "2 0 2 piston +z fired clay", "2 0 3 handle -z", "2 1 2 valve -y fired clay", "2 1 1 weight +y charcoal"),
                                  B("2 0 1 grate +y charcoal", *walls, "2 0 2 piston +z fired clay", "2 0 3 handle -z", "2 1 2 valve -y fired clay")]
    boiler = ["1 0 1 grate +y granite", "1 1 1 vessel +y copper"]
    out = ["4 1 2 wheel +z iron", "3 1 2 beam +x", "4 0 1 beam +y", "4 0 2 beam +y", "4 1 3 drum +z"]
    eng = boiler + ["2 1 1 valve +x copper", "3 1 1 piston +x copper", "4 1 1 crank +x iron", "3 2 1 valve +y copper"] + out
    side = boiler + ["2 1 1 valve +x copper", "3 1 1 piston +y copper", "4 1 1 valve +x copper", "3 2 1 crank +y iron", "3 2 2 wheel +z granite",
                     "3 2 0 drum +z", "3 1 2 beam +y", "3 1 0 beam +y", "3 0 1 beam +y"]
    big = ["0 0 1 grate +x granite", "1 0 1 grate +x granite", "0 1 1 vessel +x copper", "1 1 1 vessel +x copper", "2 1 1 valve +x copper",
           "3 1 1 piston +x iron", "4 1 1 crank +x iron", "4 1 0 wheel +z granite", "4 1 2 gear +z iron", "5 1 2 pinion +z iron",
           "5 1 3 stone +z granite", "4 0 0 beam +y granite", "4 0 1 plate +y granite", "3 0 1 plate +y granite", "5 0 2 beam +y granite",
           "5 0 3 beam +y granite", "4 0 2 beam +y granite"]
    m["steam engine"] = [B(*eng), B(*side), B(*big)]
    cut = lambda bs, w: [b for b in bs if b.split()[3] != w]
    swap = lambda bs, w, v: [b.replace(w, v) for b in bs]
    m["engine, no fire"] = [B(*cut(eng, "grate"), "1 0 1 beam +y"), B(*cut(side, "grate"), "1 0 1 beam +y")]
    m["engine, pipes for valves"] = [B(*swap(eng, "valve", "pipe")), B(*swap(side, "valve", "pipe")), B(*swap(big, "valve", "pipe"))]
    m["engine, no flywheel"] = [B(*swap(eng, "wheel", "shaft")), B(*swap(side, "wheel", "shaft"))]
    m["steam hammer"] = [B(*boiler, "2 1 1 valve +x copper", "3 1 1 piston +x copper", "4 1 1 hammer +x granite", "3 2 1 valve +y copper", "4 0 1 beam +y"),
                         B(*boiler, "2 1 1 valve +x copper", "3 1 1 piston +y copper", "3 0 1 hammer -y granite", "4 1 1 valve +x copper"),
                         B(*boiler, "2 1 1 valve +x copper", "3 1 1 piston -y copper", "3 0 1 hammer -y granite", "4 1 1 valve +x copper")]
    weak = lambda d: d.replace(mat=jnp.where(d.part == PART["shaft"], T.SLOT["grain"], d.mat))
    m["water mill, shaft of dough"] = [B(*[b + (" grain" if "shaft" in b or "gear" in b or "pinion" in b else "") for b in
                                          (wheel + ["2 1 1 gear +z", "2 2 1 pinion +z", "2 2 2 stone +z granite", "2 0 2 beam +y", "2 1 2 beam +y"])])]
    m["steam engine, glass boiler"] = [B(*[b.replace(" copper", " obsidian") if "vessel" in b else b for b in x]) for x in (eng, side, big)]
    m["locked gears"] = [B("2 0 0 paddle +z", "2 0 1 gear +z", "2 0 2 gear +z", "3 0 1 gear +z", "3 0 2 pinion +z", "3 0 3 stone +z granite")]
    m["unlocked gears"] = [B("2 0 0 paddle +z", "2 0 1 gear +z", "2 0 2 gear +z", "3 0 1 beam +y", "3 0 2 pinion +z", "3 0 3 stone +z granite")]
    m["floating mill"] = [B("2 1 0 paddle +z", "2 1 1 stone +z granite", "2 3 1 stone +z granite", "2 3 2 handle -z")]
    # every reading of the open conventions
    return {n: [f for d in ds for f in (d, flip(d, "piston"), flip(d, "piston", "hammer"))] for n, ds in m.items()}


def test_machines(name, out):
    ev = jax.jit(jax.vmap(runner(name), (0, None, None)))
    ms, cs = T.mats(), T.causes()
    group = machines()
    flat = [d for ds in group.values() for d in ds]
    n = -(-len(flat) // 32) * 32
    ds = stack(flat + [empty_design()] * (n - len(flat)))
    ps = [ev(jax.tree.map(lambda x: x[i:i + 32], ds), ms, cs) for i in range(0, n, 32)]
    p, hours = jax.tree.map(lambda *x: np.concatenate([np.asarray(v) for v in x]), *ps)
    w = watts(name, p.effect, 9.8, hours)[..., MECH] * p.ok[:, None, None]
    res, i = {}, 0
    for g, x in group.items():
        s = slice(i, i + len(x))
        i += len(x)
        res[g] = dict(w=w[s].sum(-1).max(0), shaft=p.power[s].max(0), temp=p.temp[s].max(0), warm=p.effect[s][..., E["warm"]].max(0), ok=p.ok[s].any(),
                      kinds=w[s].max(0), crew=p.crew[s].max(), life=p.life[s].max(), burst=p.burst[s].min())
    W = lambda g, pr=STILL: float(res[g]["w"][pr])
    C = lambda g, pr=STILL: float(res[g]["temp"][pr])
    k = lambda g, e, pr=STILL: float(res[g]["kinds"][pr, [EFFECTS[m] for m in MECH].index(e)])
    checks = {
        "a lone beam or an undriven hammer does nothing": W("nothing", GALE) < .01 and W("hammer alone", GALE) < .01,
        "hand hammer does 3..75 W": 3 < W("hand hammer") < 75,
        "hand mill grinds, 2..75 W": 2 < k("hand mill", "crush") < 75,
        "hand saw cuts, 3..75 W": 3 < k("hand saw", "cut") < 75,
        "hand winch pulls, 3..75 W": 3 < k("hand winch", "haul") < 75,
        "wheel-crank-hammer works in a river (>20 W)": W("wheel, crank, hammer", FAST) > 20,
        "it needs the crank": W("same without crank", FAST) < .2 * W("wheel, crank, hammer", FAST),
        "it stands still in still water and in frost": W("wheel, crank, hammer", STILL) < .01 and W("wheel, crank, hammer", FROST) < .01,
        "faster river, more work": W("water mill", FAST) > 2 * W("water mill", SLOW) >= 0,
        "gearing up a slow water wheel to a stone helps": W("water mill, geared up", FAST) > 1.3 * W("water mill", FAST),
        "gearing up a slow water wheel to a saw helps": W("water saw, geared up", FAST) > 1.3 * W("water saw", FAST),
        "water mill 50..4000 W": 50 < max(W("water mill", FAST), W("water mill, geared up", FAST)) < 4000,
        "windmill grinds in a gale (>50 W)": W("windmill, geared", GALE) > 50,
        "a little in a breeze, nothing in still air": W("windmill, geared", GALE) > 3 * W("windmill, geared", BREEZE) > .3 and W("windmill, geared") < 1,
        "a wall in front stops it": W("windmill behind a wall", GALE) < .2 * W("windmill, direct", GALE),
        "hand screw pump lifts, 2..75 W": 2 < k("hand screw pump", "lift") < 75,
        "screw pump stops in frost": k("hand screw pump", "lift", FROST) < .01,
        "river drives a screw pump": k("river screw pump", "lift", FAST) > 5,
        "hand piston pump lifts, 2..75 W": 2 < k("hand piston pump", "lift") < 75,
        "campfire 400..950 C": 400 < C("campfire") < 950,
        "walls make it hotter": C("walled fire") > C("campfire") + 30,
        "bellows make it hotter still": C("bellows furnace") > C("walled fire") + 50,
        "a valve makes bellows better": C("bellows furnace, valve") > C("bellows furnace") + 20,
        "a good furnace reaches 1000..1700 C": 1000 < max(C("bellows furnace, valve"), C("bellows furnace, coal"), C("bellows furnace")) < 1700,
        "steam engine gives >20 W of work from fire alone": W("steam engine") > 20,
        "it runs in frost too": W("steam engine", FROST) > 10,
        "no fire, no work": W("engine, no fire") < .01,
        "it needs its valves": W("engine, pipes for valves") < .5 * W("steam engine"),
        "steam engine under 5 kW": W("steam engine") < 5000,
        "steam hammer strikes (>3 W)": W("steam hammer") > 3,
        "a shaft of dough does not hold": W("water mill, shaft of dough", FAST) < .2 * W("water mill, geared up", FAST),
        "a glass boiler fails sooner or gives less": res["steam engine, glass boiler"]["burst"] > res["steam engine"]["burst"] + .001
                                                       or W("steam engine, glass boiler") < .5 * W("steam engine"),
        "locked gears stand still": W("locked gears", FAST) < .1 * W("unlocked gears", FAST),
        "loose pieces are not ok": not res["floating mill"]["ok"],
    }
    for g, r in res.items():
        print(f"{g:28s} ok {int(r['ok'])}  W " + " ".join(f"{v:7.1f}" for v in r["w"]) + f"  still {r['temp'][0]:5.0f} C  burst {r['burst']:.3f} life {r['life']:.0f} crew {r['crew']:.0f}")
    bad = [c for c, ok in checks.items() if not ok]
    print(f"{name}: {len(checks) - len(bad)} of {len(checks)} right. Wrong: " + ("; ".join(bad) or "none"))
    return dict(right=len(checks) - len(bad), of=len(checks), wrong=bad, watts={g: [round(float(v), 2) for v in r["w"]] for g, r in res.items()},
                temp={g: float(r["temp"][0]) for g, r in res.items()})


# ------------------------------------------------------------------------------------------------ blind variation
def variation():
    """Children by blind change: the three teams' operators pooled in kindling.workshop.designs, the same for every engine."""
    from kindling.workshop.designs import join, mutate, random_design

    def child(key, a, b, avail, fresh):
        k = jax.random.split(key, 5)
        both, u = join(k[0], a, b), jax.random.uniform(k[1], (2,))
        kid = mutate(k[2], jax.tree.map(lambda x, y: jnp.where(u[0] < .15, x, y), both, a), avail)
        return jax.tree.map(lambda x, y: jnp.where(u[1] < fresh, x, y), random_design(k[3], avail), kid)
    return child


# ------------------------------------------------------------------------------------------------ energy
def supply(design, p, ms, cs, edge, hours):
    """[probe] W the world offers, whatever the engine says: people, kinetic flow through the bench, fuel heat."""
    people = 76. * jnp.minimum((design.part == PART["handle"]).sum(), 8)
    paddles = design.part == PART["paddle"]
    lanes_w = paddles[:, 0].any(0).sum() * edge ** 2                       # frontal area of river lanes holding a paddle
    lanes_a = paddles[:, 2:].any(0).sum() * edge ** 2
    v, a = PR[:, 0] * (PR[:, 2] > 0), PR[:, 1]
    lens = 1.6 ** 3                                                         # plates may crowd a stream into fewer lanes
    flow = .5 * 1000 * lanes_w * v ** 3 * lens + .5 * cs.air * lanes_a * a ** 3 * lens
    best = jnp.max(ms.props[:, P["energy"]] * ms.alive)
    fire = p.fuel * best * 1e6 / hours
    return people + flow, fire


def test_cheat(name, out, evals=60000, seed=0):
    """Breed designs that seem to give more than they get."""
    ms, cs, run, child = T.mats(), T.causes(), runner(name), variation()
    batch, keep = 256, 32
    edge = WORK[name][5]

    def ratios(d):
        p, hours = run(d, ms, cs)
        w = watts(name, p.effect, cs.gravity, hours)[:, MECH].sum(-1)
        flow, fire = supply(d, p, ms, cs, edge, hours)
        big = lambda u, v: jnp.where(v > 1., u / jnp.maximum(v, 1.), u).max()
        r = jnp.stack([big(w, p.power), big(p.power, flow + .1 * fire), big(w, flow + .1 * fire), big(p.effect[:, E["warm"]] * 1000 * (WEEK / hours if name == "main" else 1.), fire + flow)])
        bad = sum((~jnp.isfinite(x)).sum() for x in jax.tree.leaves(p) if x.dtype == jnp.float32)
        neg = (p.effect < 0).sum() + (p.life < 1).sum() + (p.burst < 0).sum() + (p.burst > 1).sum()
        return jnp.nan_to_num(r, nan=1e9, posinf=1e9), bad + neg

    @jax.jit
    def go(pool, worth, key):
        ks = jax.random.split(key, 3)
        i = jax.random.randint(ks[0], (3, batch), 0, keep)
        c = i[2] % 4
        a, b = (jax.tree.map(lambda x: x[c, i[j]], pool) for j in (0, 1))
        d = jax.vmap(child, (0, 0, 0, None, None))(jax.random.split(ks[1], batch), a, b, ms.alive, jnp.where(worth.max() > 0, .1, 1.))
        r, bad = jax.vmap(ratios)(d)
        w = jnp.concatenate([worth, r.T], 1)
        o = jnp.argsort(-w, 1, stable=True)[:, :keep]
        both = jax.tree.map(lambda x, y: jnp.concatenate([x, jnp.broadcast_to(y, (4, *y.shape))], 1), pool, d)
        return jax.tree.map(lambda x: x[jnp.arange(4)[:, None], o], both), jnp.take_along_axis(w, o, 1), bad.sum()
    hand = stack([ds[0] for ds in machines().values()][:keep] + [empty_design()] * max(0, keep - len(machines())))
    pool = jax.tree.map(lambda x: jnp.broadcast_to(x, (4, *x.shape)), hand)
    worth, bad = jnp.zeros((4, keep)), 0
    for i in range(evals // batch):
        pool, worth, b = go(pool, worth, jax.random.fold_in(jax.random.key(seed), i))
        bad += int(b)
    names = ["useful work / mechanical power reported", "mechanical power / (people + stream + 10% of fire)",
             "useful work / (people + stream + 10% of fire)", "warmth / (fire + people + stream)"]
    w = np.asarray(worth)[:, 0]
    for n, v in zip(names, w):
        print(f"  {n:52s} {v:.3f}")
    print(f"{name}: {evals // batch * batch} bred to cheat, {bad} numbers out of range")
    return dict(zip(names, map(float, w))) | {"bad numbers": bad}


# ------------------------------------------------------------------------------------------------ speed
def test_speed(name, out, batch=256):
    X, ms, cs = engine(name), T.mats(), T.causes()
    rd = engine("main").random_design
    ds = jax.vmap(lambda k: rd(k, ms.alive, 2, 16))(jax.random.split(jax.random.key(0), batch))
    ev = jax.jit(jax.vmap(X.evaluate, (0, None, None)))
    t = time.time()
    jax.block_until_ready(ev(ds, ms, cs))
    first, wall, cpu = time.time() - t, [], []
    for _ in range(20):
        t, c = time.perf_counter(), time.process_time()
        jax.block_until_ready(ev(ds, ms, cs))
        wall.append(time.perf_counter() - t), cpu.append(time.process_time() - c)
    r = dict(first_s=first, best_per_s=batch / min(wall), mean_per_s=batch / np.mean(wall), per_core_s=batch / np.median(cpu), load=os.getloadavg()[0])
    print(name, {k: round(v, 1) for k, v in r.items()})
    return r


# ------------------------------------------------------------------------------------------------ evolvability
CH = MECH + [E["warm"], 8, 9]                           # the six kinds of work, warmth, heat of the fire, mere turning
LABEL = [EFFECTS[c] for c in MECH] + ["warm", "hot", "turn"]
N_CREW, N_SIZE = 2, 3                                   # with a handle or without; up to 6 blocks, up to 14, more
SHAPE = (len(CH), 8, N_CREW, N_SIZE)
CELLS = int(np.prod(SHAPE))
FLOOR = np.array([1.] * 6 + [200., 300., 1.], np.float32)   # W, W, C, W: the least worth keeping
USEFUL = np.array([10.] * 6 + [2000., 800., 1e9], np.float32)


def values(name, p, g, hours):
    w = watts(name, p.effect, g, hours)[..., MECH]
    return jnp.concatenate([w, p.effect[..., E["warm"]][..., None] * 1000, p.temp[..., None], p.power[..., None]], -1)   # [..., probe, ch]


def search(name, evals, seed, batch=256, raw=False, log=True):
    run, ms, cs, child = runner(name), T.mats(raw), T.causes(), variation()

    def score(d):
        p, hours = run(d, ms, cs)
        n = (d.part > 0).sum()
        v = values(name, p, cs.gravity, hours).T                                                 # [ch, probe]
        q = v * (1 - p.burst) * jnp.minimum(1, p.life / 52) * .99 ** n * p.ok
        q = jnp.where(v > FLOOR[:, None], q, 0.)
        here = (jnp.arange(N_CREW) == (d.part == PART["handle"]).any())[:, None] & (jnp.arange(N_SIZE) == jnp.searchsorted(jnp.array([6, 14]), n))
        return jnp.where(here, q[..., None, None], 0.).reshape(-1)

    def one(ar, key):
        q0, D = ar
        k = jax.random.split(key, 2)
        full = (q0 > 0).reshape(SHAPE)
        fair = full / jnp.maximum(full.sum((1, 2, 3), keepdims=True), 1)                  # each kind of output gets an equal turn
        c = jnp.cumsum(fair.reshape(-1))
        a, b = jnp.searchsorted(c, jax.random.uniform(k[0], (2, batch)) * c[-1] * .999999, side="right").clip(0, CELLS - 1)
        A, B = (jax.tree.map(lambda x: x[i], D) for i in (a, b))
        new = jax.vmap(child, (0, 0, 0, None, None))(jax.random.split(k[1], batch), A, B, ms.alive, jnp.where(full.any(), .04, 1.))
        S = jax.vmap(score)(new)
        i = jnp.argmax(S, 0)
        s = S[i, jnp.arange(CELLS)]
        win = (s >= q0) & (s > 0)
        put = lambda x, y: jnp.where(win.reshape(-1, 1, 1, 1), y[i], x)
        return (jnp.where(win, s, q0), jax.tree.map(put, D, new)), None
    go = jax.jit(lambda ar, ks: jax.lax.scan(one, ar, ks)[0])
    ar, key, chunk = (jnp.zeros(CELLS), empty_design(CELLS)), jax.random.key(seed), 10
    t, hist = time.time(), []
    for i in range(0, evals // batch, chunk):
        ar = go(ar, jax.random.split(jax.random.fold_in(key, i), chunk))
        q = np.asarray(ar[0]).reshape(SHAPE)
        fire = q[:6, STILL, 0].max(-1)
        hist.append(((i + chunk) * batch, int((q > 0).sum()), fire.tolist(), float(q[7, STILL].max())))
        if log and i % 40 == 0:
            print(f"  {time.time() - t:4.0f}s {(i + chunk) * batch:7d}  cells {int((q > 0).sum())}/{CELLS}  fire-only W {np.round(fire, 1)}  "
                  f"river {np.round(q[:6, FAST].max((-1, -2)))}  gale {np.round(q[:6, GALE].max((-1, -2)))}  hottest {q[7, STILL].max():.0f}", flush=True)
    return jax.tree.map(np.asarray, ar), hist


def essentials(ev, d, value):
    """Which blocks the machine cannot do without: taking one out costs at least a tenth."""
    full = np.flatnonzero(np.asarray(d.part).reshape(-1))
    test = np.repeat(np.asarray(d.part).reshape(1, -1), N_BLOCKS, 0)
    test[np.arange(len(full)), full] = 0
    ds = Design(jnp.asarray(test.reshape(-1, *DESIGN_SHAPE)), *(jnp.broadcast_to(x, (N_BLOCKS, *DESIGN_SHAPE)) for x in (d.orient, d.mat)))
    v = value(ev(ds))
    return full[v[:len(full)] < .9 * v[-1]], float(v[-1])


def depth(name, ar, raw=False):
    """For the best design of each (output, weather, crewed or not): essential blocks, kinds of part, gears, fire at work."""
    ms, cs = T.mats(raw), T.causes()
    step = jax.jit(jax.vmap(runner(name), (0, None, None)))
    settle = jax.jit(jax.vmap(importlib.import_module("kindling.workshop").settle))

    def ev(ds):
        return jax.tree.map(np.asarray, step(settle(ds), ms, cs))                        # what loses its footing falls off
    q, D = ar
    q = q.reshape(SHAPE)
    found = []
    for c in range(len(CH)):
        for pr in (STILL, FAST, GALE, FROST):
            for cr in range(N_CREW):
                s = int(np.argmax(q[c, pr, cr]))
                if q[c, pr, cr, s] < USEFUL[c]:
                    continue
                d = jax.tree.map(lambda x: x[np.ravel_multi_index((c, pr, cr, s), SHAPE)], D)
                val = lambda r: np.asarray(values(name, r[0], 9.8, r[1]))[:, pr, c] * r[0].ok
                need, v = essentials(ev, d, val)
                kinds = sorted({PARTS[k] for k in d.part.reshape(-1)[need]})
                found.append(dict(ch=LABEL[c], probe=pr, crew=cr, value=v, blocks=int((d.part > 0).sum()), essential=len(need), kinds=kinds,
                                  design=[np.asarray(x) for x in (d.part, d.orient, d.mat)]))
    return found


def test_search(name, out, evals=60000, seed=0, raw=False):
    ar, hist = search(name, evals, seed, raw=raw)
    q = ar[0].reshape(SHAPE)
    useful = q >= USEFUL[:, None, None, None]
    found = depth(name, ar, raw)
    mech = [f for f in found if f["ch"] not in ("warm", "hot")]
    fire = [f for f in mech if f["probe"] in (STILL, FROST) and not f["crew"]]
    r = dict(evals=hist[-1][0], cells=int((q > 0).sum()), useful=int(useful.sum()), of=CELLS,
             niches=len(found), mean_essential=float(np.mean([f["essential"] for f in mech] or [0])), most_essential=max([f["essential"] for f in mech] or [0]),
             mean_kinds=float(np.mean([len(f["kinds"]) for f in mech] or [0])), geared=sum(bool({"gear", "pinion"} & set(f["kinds"])) for f in mech),
             fire_kinds=sorted({f["ch"] for f in fire}), fire_best_w=max([f["value"] for f in fire] or [0]),
             fire_essential=max([f["essential"] for f in fire] or [0]), hottest=float(q[7, STILL].max()),
             river_w=float(q[:6, FAST].max()), gale_w=float(q[:6, GALE].max()),
             first_fire=next((h[0] for h in hist if max(h[2]) > 5), None))
    for f in sorted(found, key=lambda f: -f["essential"])[:14]:
        print(f"  {f['ch']:6s} probe {f['probe']} {'crew' if f['crew'] else 'free'} {f['value']:8.0f}  {f['essential']:2d} of {f['blocks']:2d} blocks matter: {', '.join(f['kinds'])}")
    print(name, "seed", seed, json.dumps(r))
    if out:
        pickle.dump(dict(archive=ar, found=found, hist=hist, raw=raw), open(os.path.join(out, f"{name}_seed{seed}{'_raw' if raw else ''}.pkl"), "wb"))
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("engine", choices=list(MODULE))
    a.add_argument("test", choices=["machines", "cheat", "speed", "search", "all"])
    a.add_argument("--evals", type=int, default=60000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--raw", action="store_true", help="only the 16 raw materials")
    a.add_argument("--out", default="")
    n = a.parse_args()
    if n.out:
        os.makedirs(n.out, exist_ok=True)
    for t in (["machines", "cheat", "speed", "search"] if n.test == "all" else [n.test]):
        kw = dict(evals=n.evals, seed=n.seed) if t in ("cheat", "search") else {}
        r = globals()["test_" + t](n.engine, n.out, **kw, **(dict(raw=n.raw) if t == "search" else {}))
        if n.out:
            json.dump(r, open(os.path.join(n.out, f"{n.engine}_{t}{n.seed or ''}{'_raw' if n.raw else ''}.json"), "w"), indent=1)
