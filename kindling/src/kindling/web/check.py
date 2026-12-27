"""Does the compiled simulation agree with JAX? One week of each package, from the same world, side by side.

    python -m kindling.web.check nature people --steps 8        (slow: XLA has to compile each package first)

Ints and bools should agree exactly and floats to a few parts per million. A decision that hangs on a float
comparison can still fall the other way in a row or two; that is reported, not hidden.
"""
import argparse
import importlib
import pickle
import tempfile
from pathlib import Path
import jax
import numpy as np
from ..core.grid import make_grid
from . import build
from .sim import INITS



def start(cfg, seed=4, cache=None):
    """A world made by JAX from the packages' own `init`s, as numpy (key raw)."""
    from .. import planet
    from ..core.state import empty_world
    if cache and Path(cache).exists():
        return pickle.loads(Path(cache).read_bytes())
    g = make_grid(cfg.n_face)
    w = empty_world(cfg, planet.planet_key(seed)).replace(causes=planet.causes_from_seed(seed))
    for p in INITS:
        m = importlib.import_module(f"kindling.{p}")
        if hasattr(m, "init"):
            w = jax.jit(lambda w: m.init(w, cfg, g))(w)
    w = jax.tree.map(build.raw, w)
    if cache:
        Path(cache).write_bytes(pickle.dumps(w))
    return w


def diff(names, want, got, rtol=1e-4, atol=1e-5):
    """[(name, share of elements that differ, largest relative error)] for leaves that differ."""
    out = []
    for n, a, b in zip(names, want, got):
        if a.dtype.kind == "f":
            with np.errstate(all="ignore"):
                e = np.abs(a.astype(np.float64) - b) / (np.abs(a) + atol / rtol)
            e = np.where((a == b) | (np.isnan(a) & np.isnan(b)), 0, np.where(np.isnan(e), np.inf, e))
            bad, worst = float((e > rtol).mean()) if e.size else 0., float(e.max()) if e.size else 0.
        else:
            bad, worst = float((a != b).mean()) if a.size else 0., 0.
        if bad or worst > 1e-5:
            out.append((n, bad, worst))
    return out


def check(cfg, packages, w, steps=(0,), verbose=True):
    """Runs every package's step on `w` with the clock set to each of `steps`. Returns {package: {step: diffs}}."""
    g = make_grid(cfg.n_face)
    res = {}
    for p in packages:
        mod = importlib.import_module(f"kindling.{p}")
        f = lambda w: mod.step(w, cfg, g, jax.random.fold_in(w.key, w.step))
        m = build.WebModule()
        m.state("w", w)
        m.entry("step", f, reads=["w"], writes=["w"])
        jf = jax.jit(f)
        res[p] = {}
        with tempfile.TemporaryDirectory() as d:
            r = m.build(Path(d) / "s.wasm")["regions"]["w"]
            for s in steps:
                x = w.replace(step=np.int32(s))
                got, _ = build.node(Path(d) / "s.wasm", [dict(set=build.pack(r, x), at=r["start"]), dict(call="step"), dict(get=r["start"], end=r["end"])])
                want = [build.raw(q).astype(l["dtype"]) for q, l in zip(jax.tree.leaves(jf(x)), r["leaves"])]
                res[p][s] = diff([l["name"] for l in r["leaves"]], want, build.unpack(r, got[0]))
                if verbose:
                    print(f"{p} week {s}: " + (", ".join(f"{n} {b:.2%} off, worst {e:.1e}" for n, b, e in res[p][s]) or "agrees everywhere"), flush=True)
    return res


def check_init(cfg, packages, seed=4):
    """Every package's `init`, each from the world JAX has made so far."""
    from .. import planet
    from ..core.state import empty_world
    g = make_grid(cfg.n_face)
    w = empty_world(cfg, planet.planet_key(seed)).replace(causes=planet.causes_from_seed(seed))
    for p in packages:
        mod = importlib.import_module(f"kindling.{p}")
        if not hasattr(mod, "init"):
            continue
        f = lambda w: mod.init(w, cfg, g)
        want = jax.jit(f)(w)
        got, _ = build.compile_and_run(f, w)
        names = build.key_names(want)
        show(f"{p}.init", diff(names, [build.raw(x) for x in jax.tree.leaves(want)], jax.tree.leaves(got)))
        w = want


def show(what, d, most=12):
    print(f"{what}: " + (", ".join(f"{n} {b:.2%} off, worst {e:.1e}" for n, b, e in d[:most]) + (f" and {len(d) - most} more" if len(d) > most else "")
                         or "agrees everywhere"), flush=True)


def whole(folder, seed=4, weeks=26, whole_world=True):
    """The built module against JAX: a planet from its seed, then week by week from JAX's own state each time (so that
    one week's rounding is judged, not chaos), with the recorder's notes and frames."""
    import json
    import jax.numpy as jnp
    from ..core.config import Cfg
    from ..history import observe as O
    from ..history.ways import ways
    from .sim import simulation
    from .. import planet
    folder = Path(folder)
    lay = json.loads((folder / "kindling.json").read_text())
    cfg, R = Cfg(**lay["cfg"]), lay["regions"]
    sim = simulation(cfg, whole_world)
    g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))
    area = jnp.asarray(g.area)
    names = lambda r: [l["name"] for l in R[r]["leaves"]]
    want = lambda r, t: [build.raw(q).astype(l["dtype"]) for q, l in zip(jax.tree.leaves(t), R[r]["leaves"])]
    run = lambda calls: build.node(folder / "kindling.wasm", calls)[0]
    put = lambda r, t: dict(set=build.pack(R[r], t), at=R[r]["start"])
    get = lambda r: dict(get=R[r]["start"], end=R[r]["end"])
    causes = planet.causes_from_seed(seed)
    w = jax.jit(sim["create"])(jnp.int32(seed), causes)
    out = run([put("create.in", dict(seed=np.int32(seed), causes=causes)), dict(call="create"), get("w")])
    show("create", diff(names("w"), want("w", w), build.unpack(R["w"], out[0])))
    eye = O.new_eye(w, cfg)

    @jax.jit
    def week(w, eye):
        w2 = jax.tree.map(lambda a, b: jnp.asarray(a, b.dtype), sim["step"](w), w)
        return w2, *O.observe(w, w2, eye)
    snap = jax.jit(lambda w, eye: O.snap(w, eye, area, ways(w, cfg, g)))
    for t in range(weeks):
        w2, eye2, notes = week(w, eye)
        a = run([put("w", w), put("eye", eye), dict(call="step"), get("w"), get("eye"), get("notes")])
        for r, x, b in (("w", w2, a[0]), ("eye", eye2, a[1]), ("notes", notes, a[2])):
            d = diff(names(r), want(r, x), build.unpack(R[r], b))
            if d:
                show(f"week {t}, {r}", d)
        w, eye = w2, eye2
        if (t + 1) % 13 == 0:
            eye2, x = snap(w, eye)
            a = run([put("w", w), put("eye", eye), dict(call="frame"), get("frame"), get("eye")])
            show(f"frame after week {t}", diff(names("frame"), want("frame", x), build.unpack(R["frame"], a[0])))
            eye = eye2
    print(f"{weeks} weeks compared", flush=True)


if __name__ == "__main__":
    from .sim import PHONE
    a = argparse.ArgumentParser()
    a.add_argument("packages", nargs="*", help="none: check the module in --module as a whole")
    a.add_argument("--init", action="store_true", help="check the packages' init instead of step")
    a.add_argument("--module", default="viewer/sim")
    a.add_argument("--weeks", type=int, nargs="+", default=[3, 4, 52])
    a.add_argument("--world", default=None, help="pickle to reuse the starting world from")
    a = a.parse_args()
    if a.init:
        check_init(PHONE, a.packages or INITS)
    elif not a.packages:
        whole(a.module, weeks=max(a.weeks))
    else:
        check(PHONE, a.packages, start(PHONE, cache=a.world), a.weeks)
