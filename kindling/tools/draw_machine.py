"""Draw machines as PNG: small solids, back to front, with the river below, the wind above, and what each one does.

  python tools/draw_machine.py found.pkl out.png [--top 12]            machines kept by tools/workshop_bench.py ... search
  python tools/draw_machine.py runs/x/designs.json out.png [--id 17]   machines invented in a recording

or `sheet([(design, title, omega or None), ...], mats)` from Python. Loose blocks and blocks that never move look duller;
moving ones have a red edge. A small arrow marks which way a valve lets things through.
"""
import argparse
import json
import os
import pickle
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src")]
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from kindling.core.names import P, PART, PARTS

SUN = np.array([-.35, .8, -.5]) / np.linalg.norm([-.35, .8, -.5])
PAPER, INK = (246, 243, 236), (50, 46, 40)


def _turn(axis, sign):
    """Rotation taking local +y to the part's axis."""
    a, b = np.eye(3)[axis] * sign, np.eye(3)[(axis + 1) % 3]
    return np.stack([b, a, np.cross(b, a)], 1)


def _prism(r, h, n=12, y=0., cx=0., cz=0.):
    t = np.arange(n) * 2 * np.pi / n + np.pi / n
    ring = np.stack([r * np.cos(t) + cx, np.zeros(n), r * np.sin(t) + cz], 1)
    lo, hi = ring + [0, y - h / 2, 0], ring + [0, y + h / 2, 0]
    return [hi, lo[::-1]] + [np.array([lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]]) for i in range(n)]


def _box(sx, sy, sz, at=(0, 0, 0)):
    s, at, out = np.array([sx, sy, sz]) / 2, np.array(at), []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = np.eye(3)[(ax + 1) % 3], np.eye(3)[(ax + 2) % 3]
            out.append(np.array([(np.eye(3)[ax] * sg + a * u + b * v) * s + at for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    return out


def _spokes(n, r, w, h):
    out = []
    for i in range(n):
        c, s = np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)
        out += [f @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) for f in _box(r, h, w, (r / 2, 0, 0))]
    return out


SHAPES = dict(
    beam=_prism(.13, 1, 4), plate=_box(.92, .92, .92), shaft=_prism(.07, 1, 8), wheel=_prism(.48, .14, 18) + _prism(.07, 1, 8),
    gear=_spokes(12, .5, .09, .2) + _prism(.4, .2, 16) + _prism(.07, 1, 8), pinion=_spokes(6, .24, .09, .3) + _prism(.17, .3, 8) + _prism(.07, 1, 8),
    crank=_prism(.07, 1, 8) + _box(.16, .1, .5, (0, 0, .2)) + _prism(.06, .5, 8, .2, 0, .4), paddle=_spokes(6, .5, .05, .7) + _prism(.07, 1, 8),
    handle=_prism(.05, .7, 8) + _prism(.05, .5, 8, .3, .3) + _box(.36, .07, .08, (.15, .1, 0)), hammer=_prism(.06, 1, 6) + _box(.5, .36, .36, (0, .25, 0)),
    blade=_spokes(16, .47, .16, .04) + _prism(.36, .04, 16) + _prism(.05, 1, 6), stone=_prism(.46, .42, 16) + _prism(.07, 1, 8),
    screw=_prism(.07, 1, 8) + _prism(.36, .06, 10, -.35) + _prism(.36, .06, 10, 0) + _prism(.36, .06, 10, .35),
    drum=_prism(.33, .8, 14) + _prism(.42, .06, 14, .42) + _prism(.42, .06, 14, -.42), vessel=_prism(.44, .7, 14) + _prism(.3, .92, 14),
    pipe=_prism(.16, 1, 10), valve=_prism(.14, 1, 10) + _prism(.3, .3, 6), piston=_prism(.32, .6, 14, -.2) + _prism(.07, 1, 8),
    grate=_box(.95, .3, .95, (0, -.3, 0)) + _prism(.3, .3, 6, .0), weight=_box(.7, .8, .7),
    spring=sum((_prism(.28, .08, 10, y) for y in (-.4, -.13, .13, .4)), []) + _prism(.05, 1, 6))


def colour(props):
    try:
        from kindling.materials import material_color
        return np.clip(np.asarray(material_color(props), float), 0, 1) ** (1 / 2.2) * 255        # it is linear light
    except ImportError:
        return np.array([176, 128, 82.]) if props[P["energy"]] > 2 else np.array([150, 150, 148.])


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def picture(design, mats=None, title="", omega=None, size=470):
    pt, o, m = (np.asarray(v).reshape(6, 5, 4) for v in (design.part, design.orient, design.mat))
    om = np.abs(np.asarray(omega).reshape(6, 5, 4)) if omega is not None else np.zeros((6, 5, 4))
    k, im = size / 9.4, Image.new("RGB", (size, size + 60), PAPER)
    dr = ImageDraw.Draw(im)
    c30, s30 = np.cos(np.pi / 6), .5
    proj = lambda p: np.stack([(p[:, 0] - p[:, 2]) * c30 * k + size * .40, (p[:, 0] + p[:, 2]) * s30 * k * .9 - p[:, 1] * k + size * .60 + 30], 1)
    quad = lambda y: [tuple(q) for q in proj(np.array([[0, y, 0], [6, y, 0], [6, y, 4], [0, y, 4.]]))]
    dr.polygon(quad(0), fill=(214, 226, 230), outline=(180, 196, 202))
    for z in (.5, 1.5, 2.5, 3.5):                                          # the river's way
        a, b, c, d = proj(np.array([[.2, 0, z], [5.8, 0, z], [5.55, 0, z - .12], [5.55, 0, z + .12]]))
        dr.line([tuple(a), tuple(b)], fill=(178, 200, 210), width=2)
        dr.line([tuple(c), tuple(b), tuple(d)], fill=(178, 200, 210), width=2)
    for x, y, z in sorted(np.argwhere(pt > 0).tolist(), key=sum):
        name = PARTS[pt[x, y, z]]
        ax, sg = o[x, y, z] // 2, 1 - 2 * (o[x, y, z] % 2)
        if name in ("grate", "plate", "vessel", "weight"):
            ax, sg = 1, 1
        R, moving, faces = _turn(ax, sg), om[x, y, z] > .05, []
        base = np.array([165, 145, 120.]) if mats is None else colour(np.asarray(mats.props)[m[x, y, z]])
        if omega is not None and not moving:
            base = .8 * base + .2 * np.array(PAPER)
        for f in SHAPES[name]:
            q = f @ R.T
            n = np.cross(q[1] - q[0], q[2] - q[0])
            faces.append((q.mean(0) @ np.array([1, 1.1, 1]), q, n / (np.linalg.norm(n) + 1e-9)))
        at = np.array([x + .5, y + .5, z + .5])
        for _, q, n in sorted(faces, key=lambda t: t[0]):
            col = np.array([232, 120, 40]) if name == "grate" and q.mean(0)[1] > -.16 else base * (.6 + .4 * abs(n @ SUN))
            edge = (176, 52, 30) if moving else tuple((base * .45).astype(int))
            dr.polygon([tuple(v) for v in proj(q + at)], fill=tuple(np.clip(col, 0, 255).astype(int)), outline=edge)
        if name == "valve":
            d = np.eye(3)[ax] * sg
            u = np.eye(3)[(ax + 1) % 3] * .18
            tip = proj(np.array([at + d * .5, at + d * .1 + u, at + d * .1 - u]))
            dr.polygon([tuple(v) for v in tip], fill=(30, 90, 140))
    for i, line in enumerate(title.split("\n")[:7]):
        dr.text((10, 8 + 16 * i), line, fill=INK, font=_font(13))
    return im


def sheet(items, mats=None, cols=4, size=470):
    """items: [(design, title, omega or None)] -> one image."""
    rows = -(-len(items) // cols)
    out = Image.new("RGB", (cols * size, rows * (size + 60)), PAPER)
    for i, (d, t, om) in enumerate(items):
        out.paste(picture(d, mats, t, om, size), ((i % cols) * size, (i // cols) * (size + 60)))
    return out


def main():
    import jax
    import jax.numpy as jnp
    from kindling.core.state import Design
    a = argparse.ArgumentParser()
    a.add_argument("source"), a.add_argument("out")
    a.add_argument("--top", type=int, default=12)
    a.add_argument("--id", type=int, nargs="*")
    a.add_argument("--ch", nargs="*", help="only these outputs, for a search archive")
    a.add_argument("--probe", type=int, nargs="*", help="only the best in these weathers, for a search archive")
    a.add_argument("--free", action="store_true", help="only machines nobody pushes, for a search archive")
    n = a.parse_args()
    wrap = lambda s: "\n".join(textwrap.wrap(s, 66))
    if n.source.endswith(".json"):
        rows = json.load(open(n.source))
        rows = [r for r in rows if n.id is None or r["id"] in n.id][:n.top]
        items = [(Design(*(np.array(r[k]) for k in ("part", "orient", "mat"))), f"{r['id']} {r['name']}\n" + wrap(r["text"]), np.array(r["omega"])) for r in rows]
        return sheet(items).save(n.out)
    from kindling.workshop import describe, evaluate, testbed
    got = pickle.load(open(n.source, "rb"))
    ms, cs, ev = testbed.mats(got["raw"]), testbed.causes(), jax.jit(evaluate)
    found = [f for f in got["found"] if (not n.ch or f["ch"] in n.ch) and (not n.probe or f["probe"] in n.probe) and not (n.free and f["crew"])]
    items, seen = [], set()
    for f in sorted(found, key=lambda f: (-len(f["kinds"]), -f["essential"])):
        same = bytes(np.asarray(f["design"][0]))                    # one machine may be the best at several things
        if same in seen or len(items) == n.top:
            continue
        seen.add(same)
        d = Design(*(jnp.asarray(x) for x in f["design"]))
        p = jax.tree.map(np.asarray, ev(d, ms, cs))
        items.append((d, wrap(describe(d, p, ms)), p.omega))
    sheet(items, ms).save(n.out)


if __name__ == "__main__":
    main()
