"""Give an old recording what new ones have from the start: where the water goes, heights to 1/256 m, and rivers that
stay the size they are over many years.

  python -m kindling.history.upgrade runs/old runs/new

Nothing is simulated: drainage and heights come from the checkpoints, the rivers are the mean over all years recorded.
A recording in which gods acted is refused, because the drainage they changed cannot be told from its checkpoints alone.
Everything else is linked, not copied; the old recording is not touched."""
import os
import shutil
import sys
from pathlib import Path
import numpy as np
from ..core.grid import make_grid
from . import store
from .observe import RIVER_HI, RIVER_LO, _river


def upgrade(old, new):
    old, new = Path(old), Path(new)
    m = store.read_json(old / "manifest.json")
    if all(x.get("steady") for x in m["land"]):
        raise ValueError(f"{old} needs no upgrade")
    if store.read_json(old / "actions.json", []):
        raise ValueError(f"gods changed the land in {old}")
    cks = store.checkpoints(old)
    if not cks:
        raise ValueError(f"{old} has no checkpoints to take the drainage from")
    C, n = 6 * m["n_face"] ** 2, m["n_frames"]
    lands = [store.read_land(old / x["path"], C) for x in m["land"]]
    ends = [x["frame"] for x in m["land"][1:]] + [n]
    flow = sum(np.where(d["river"] > 0, RIVER_LO * (RIVER_HI / RIVER_LO) ** ((d["river"] - 1.) / 254), 0) * (e - x["frame"])
               for x, d, e in zip(m["land"], lands, ends)) / n
    worlds = []
    for s, p in cks:
        (w, _), _ = store.load_tree(p)
        worlds.append((s, np.asarray(w.land.height), np.asarray(w.land.down)))
    down = worlds[0][2]
    if any((d != down).any() for _, _, d in worlds):
        raise ValueError(f"the drainage in {old} changed on the way")
    way = make_grid(m["n_face"]).nbr == down[:, None]
    down = np.where(way.any(1), way.argmax(1), 255)
    out, last = [], None
    for x, d in zip(m["land"], lands):
        h = d["height"].astype(np.float64)
        exact = min(worlds, key=lambda w: (np.abs(w[1] - h).max() > .6, abs(w[0] - m["step0"] - x["frame"] * m["steps_per_frame"])))[1]
        z = np.where(np.abs(exact - h) <= .6, exact, h)
        if last is not None and np.abs(z - last).max() <= 5 and ((z > 0) == (last > 0)).all():
            continue
        last, q = z, np.round(z * 256).astype(int)
        q = np.where(z > 0, np.maximum(q, 1), q)
        metres = (q + 128) >> 8
        out.append((x, store.pack_land(metres, d["plate"], np.asarray(_river(flow, z)), down, q - (metres << 8))))
    if new.exists():
        raise ValueError(f"{new} is already there")

    def link(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)
    shutil.copytree(old, new, copy_function=link, ignore=lambda d, names: [f for f in names if f.startswith("land_") or f == "manifest.json"])
    for x, b in out:
        store.write_atomic(new / x["path"], b)
    m["land"] = [{**x, "steady": True} for x, _ in out]
    store.write_atomic(new / "manifest.json", store.dumps(m))
    return len(lands), len(out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        print("%d land files became %d" % upgrade(*sys.argv[1:]))
    except ValueError as e:
        sys.exit(str(e))
