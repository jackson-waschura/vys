"""Is the JavaScript around the compiled simulation the same as the Python it was ported from?

`book` feeds the notes and frames of a browser run to history.Book and to viewer/sim/book.js and compares the tables;
`god` carries out actions with kindling.god and with viewer/sim/god.js on the same world and compares the worlds.
Used by tests/test_web.py on the module in viewer/sim.
"""
import json
import subprocess
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from ..core.config import Cfg
from ..core.grid import make_grid
from ..core.state import Design, Profile, empty_world
from . import build
from .check import diff
from .sim import simulation, _causes

ROOT = Path(__file__).resolve().parents[3]


def node(what, folder, *args):
    r = subprocess.run(["node", str(ROOT / "tests/web_sim.mjs"), what, str(folder), *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"web_sim.mjs {what} failed:\n" + r.stderr[-3000:])
    return r.stdout


def _tree(region, data):
    """Nested dicts by the names of the leaves."""
    out = {}
    for l, x in zip(region["leaves"], build.unpack(region, data)):
        *up, last = l["name"].split(".")
        d = out
        for k in up:
            d = d.setdefault(k, {})
        d[last] = x
    return out


def world(folder, data):
    """The World in the bytes of world.bin."""
    lay = json.loads((Path(folder) / "kindling.json").read_text())
    shape = jax.eval_shape(simulation(Cfg(**lay["cfg"]))["create"], jax.ShapeDtypeStruct((), jnp.int32), _causes())
    return jax.tree.map(jnp.asarray, build.unpack(lay["regions"]["w"], data, shape))


def working_design(folder, data, tries=300):
    """Some machine of wood that works on that world, as a god would send it."""
    from .. import workshop
    w = world(folder, data)
    d = jax.vmap(lambda k: workshop.random_design(k, jnp.arange(len(w.mats.alive)) == 0, 3, 14))(jax.random.split(jax.random.key(0), tries))
    ok = jax.jit(jax.vmap(lambda d: workshop.evaluate(d, w.mats, w.causes).ok))(d)
    return {k: np.asarray(getattr(d, k))[int(jnp.argmax(ok))].reshape(-1).tolist() for k in ("part", "orient", "mat")}


def near(a, b, tol=2e-3):
    """Equal, but for the last digit of rounded numbers."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(near(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(lambda x, y: near(x, y, tol), a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) <= tol * max(abs(a), abs(b))
    return a == b


def book(folder, out, seed=4, frames=6, act=None):
    """(tables by Python, tables by JavaScript), both as they read back from JSON."""
    from ..god import clean, describe
    from ..history.book import Book
    from ..materials import describe_material
    from ..workshop import describe as describe_design
    node("dump", folder, out, seed, frames, json.dumps(act) if act else "")
    out, lay = Path(out), json.loads((Path(folder) / "kindling.json").read_text())
    R, cfg, data, at = lay["regions"], Cfg(**lay["cfg"]), (out / "log.bin").read_bytes(), 0
    py, f, seen_frame = Book(seed, cfg, 24, describe_design=describe_design, describe_material=describe_material, describe_action=describe), 0, False
    done = act and clean(act, cfg.n_cells)
    for what, n in json.loads((out / "log.json").read_text()):
        x, at = _tree(R["frame" if what == "frame" else "notes"], data[at:at + n]), at + n
        if what == "frame":
            py.frame(f, 0, x, x["sites"][:int(x["n_sites"])], x["cast"][:int(x["n_cast"])])
            f, seen_frame = f + 1, True
        else:
            x["new"].update(design=Design(**x["new"]["design"]), prof=Profile(**x["new"]["prof"]))
            py.notes(jax.tree.map(lambda q: q[None], x), 1, what == "look" and seen_frame and done)
    for u in py.cast:
        py.cast[u]["text"] = py.life(u)
    want = json.loads(json.dumps(dict(events=py.events, cast=py.cast, sites=py.sites, peoples=py.peoples, designs=[py.designs[k] for k in sorted(py.designs)],
                                      mats=py.mats)))
    got = json.loads((out / "book.json").read_text())
    return want, got


def words(folder, out, key, n=300):
    """(texts by Python, by JavaScript) for n random materials and n random machines, and for actions of every kind."""
    from .. import materials, workshop
    from ..core.config import N_LIVING, N_MATS
    from ..god import clean, describe
    from ..god.spec import ACTIONS
    k = jax.random.split(key, 3)
    cfg = Cfg(**json.loads((Path(folder) / "kindling.json").read_text())["cfg"])
    from ..planet import causes_from_seed
    w = materials.init(empty_world(cfg, k[0]).replace(causes=causes_from_seed(4)), cfg, make_grid(cfg.n_face))
    real = np.flatnonzero(np.asarray(w.mats.alive))
    i, j, p = (jax.random.randint(x, (n,), 0, m) for x, m in zip(jax.random.split(k[1], 3), (len(real), len(real), 7)))
    P = w.mats.props
    frac, temp = jax.random.uniform(k[1], (n,)), jax.random.uniform(k[2], (n,)) * 1500
    made = jax.jit(jax.vmap(lambda a, b, f, p, t: materials.react(a, b, f, p, t, w.key)))(P[real[i]], P[real[j]], frac, p, temp)
    rows = np.concatenate([np.asarray(P)[real], np.asarray(made)])
    # machines of stuffs that exist, half of them put together from the parts of others so that more of them work
    d = jax.vmap(lambda k: workshop.random_design(k, w.mats.alive, 3, 14))(jax.random.split(k[2], n))
    prof = jax.jit(jax.vmap(lambda d: workshop.evaluate(d, w.mats, w.causes)))(d)
    pick = lambda t, r: jax.tree.map(lambda x: np.asarray(x)[r], t)
    acts = []
    for kind, (_, ps) in ACTIONS.items():
        if kind == "gift":
            continue
        for v in range(4):
            a = {"type": kind, "cell": 5}
            for name, (default, lo, hi, _) in ps.items():
                if name == "temper":
                    a[name] = lo[v]
                elif name == "mineral":
                    a[name] = v
                elif isinstance(hi, int) or name == "to_cell":
                    a[name] = [-1, 3, 7, 12][v] if name != "to_cell" or kind != "move" else 9
                elif kind != "climate" or (v + len(name)) % 3 == 0:
                    a[name] = [lo, hi, (lo + hi) / 2, lo + .37 * (hi - lo)][v]
            if kind == "climate" and "water" in a:
                a.pop("sea_m", None)
            if kind == "climate" and len(a) < 3:
                a["tilt"] = 12.5
            if a.get("uid") == -1 and kind == "move":
                a["uid"] = 4
            acts.append(clean(a, cfg.n_cells))
    acts.append({"type": "gift"})
    q = dict(mats=rows.astype(float).tolist(), acts=acts, designs=[
        dict(part=np.asarray(d.part)[r].reshape(-1).tolist(), **{f: np.asarray(getattr(prof, f))[r].astype(float).reshape(-1).tolist() for f in ("effect", "mass", "temp", "fuel", "power")},
             **{f: float(np.asarray(getattr(prof, f))[r]) for f in ("crew", "life", "burst", "ok")}) for r in range(n)])
    file = Path(out) / "words.json"
    file.write_text(json.dumps(q))
    got = json.loads(node("words", folder, file))
    want = dict(mats=[materials.describe_material(x) for x in rows], designs=[workshop.describe(pick(d, r), pick(prof, r)) for r in range(n)], acts=[describe(a) for a in acts])
    return want, got


def god(folder, out, actions, rtol=2e-5):
    """[(action, differing leaves or messages)] for actions on the world in out/world.bin."""
    from .. import god as G
    out, lay = Path(out), json.loads((Path(folder) / "kindling.json").read_text())
    R, cfg = lay["regions"]["w"], Cfg(**lay["cfg"])
    (out / "actions.json").write_text(json.dumps(actions))
    node("god", folder, out)
    answers = json.loads((out / "answers.json").read_text())
    w = world(folder, (out / "world.bin").read_bytes())
    w = w.replace(ev=w.ev.replace(kind=w.ev.kind * 0, n=jnp.int32(0)))
    g, res = make_grid(cfg.n_face), []
    names = [l["name"] for l in R["leaves"]]
    for i, a in enumerate(actions):
        try:
            v = G.apply(w, cfg, g, a)
        except G.BadAction as e:
            res.append((a, [] if answers[i].get("error") else [f"Python refused ({e}), JavaScript did not"]))
            continue
        if "error" in answers[i]:
            res.append((a, [f"JavaScript refused: {answers[i]['error']}"]))
            continue
        if answers[i]["ok"] != json.loads(json.dumps(G.clean(a, cfg.n_cells))):
            res.append((a, [f"completed differently: {answers[i]['ok']}"]))
            continue
        want = [build.raw(q).astype(l["dtype"]) for q, l in zip(jax.tree.leaves(v), R["leaves"])]
        res.append((a, diff(names, want, build.unpack(R, (out / f"god{i}.bin").read_bytes()), rtol)))
    return res
