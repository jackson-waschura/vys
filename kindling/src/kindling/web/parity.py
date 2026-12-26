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
from ..core.state import Design, Profile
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
    from ..history.book import Book
    node("dump", folder, out, seed, frames, json.dumps(act) if act else "")
    out, lay = Path(out), json.loads((Path(folder) / "kindling.json").read_text())
    R, cfg, data, at = lay["regions"], Cfg(**lay["cfg"]), (out / "log.bin").read_bytes(), 0
    py, f, seen_frame = Book(seed, cfg, 24), 0, False
    for what, n in json.loads((out / "log.json").read_text()):
        x, at = _tree(R["frame" if what == "frame" else "notes"], data[at:at + n]), at + n
        if what == "frame":
            py.frame(f, 0, x, x["sites"][:int(x["n_sites"])], x["cast"][:int(x["n_cast"])])
            f, seen_frame = f + 1, True
        else:
            x["new"].update(design=Design(**x["new"]["design"]), prof=Profile(**x["new"]["prof"]))
            py.notes(jax.tree.map(lambda q: q[None], x), 1, what == "look" and seen_frame)
    for u in py.cast:
        py.cast[u]["text"] = py.life(u)
    want = json.loads(json.dumps(dict(events=py.events, cast=py.cast, sites=py.sites, peoples=py.peoples, designs=[py.designs[k] for k in sorted(py.designs)],
                                      mats=py.mats)))
    got = json.loads((out / "book.json").read_text())
    return want, got




def god(folder, out, actions, rtol=2e-5):
    """[(action, differing leaves or messages)] for actions on the world in out/world.bin."""
    from .. import god as G
    out, lay = Path(out), json.loads((Path(folder) / "kindling.json").read_text())
    R, cfg = lay["regions"]["w"], Cfg(**lay["cfg"])
    shape = jax.eval_shape(simulation(cfg)["create"], jax.ShapeDtypeStruct((), jnp.int32), _causes())
    (out / "actions.json").write_text(json.dumps(actions))
    node("god", folder, out)
    answers = json.loads((out / "answers.json").read_text())
    w = jax.tree.map(jnp.asarray, build.unpack(R, (out / "world.bin").read_bytes(), shape))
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
