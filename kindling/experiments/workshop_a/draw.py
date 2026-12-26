"""Pictures of machines: small solids for each part, drawn back to front."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from kindling.core.names import PARTS

SUN = np.array([-.35, .8, -.5]) / np.linalg.norm([-.35, .8, -.5])
MATS = {0: (176, 128, 82), 1: (205, 188, 130), 4: (150, 150, 148), 5: (190, 112, 80), 6: (62, 60, 64), 7: (128, 96, 92),
        8: (214, 142, 70), 9: (118, 134, 156), 10: (120, 170, 150)}


def _turn(axis, sign):
    """Rotation taking local +y to the part's axis."""
    a = np.eye(3)[axis] * sign
    b = np.eye(3)[(axis + 1) % 3]
    return np.stack([b, a, np.cross(b, a)], 1)


def _prism(r, h, n=12, y=0., cx=0., cz=0.):
    t = np.arange(n) * 2 * np.pi / n + np.pi / n
    ring = np.stack([r * np.cos(t) + cx, np.zeros(n), r * np.sin(t) + cz], 1)
    lo, hi = ring + [0, y - h / 2, 0], ring + [0, y + h / 2, 0]
    return [hi, lo[::-1]] + [np.array([lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]]) for i in range(n)]


def _box(sx, sy, sz, at=(0, 0, 0)):
    s, at = np.array([sx, sy, sz]) / 2, np.array(at)
    out = []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = np.eye(3)[(ax + 1) % 3], np.eye(3)[(ax + 2) % 3]
            out.append(np.array([(np.eye(3)[ax] * sg + a * u + b * v) * s + at for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    return out


def _spokes(n, r, w, h):
    out = []
    for i in range(n):
        t = np.pi * 2 * i / n
        c, s = np.cos(t), np.sin(t)
        m = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        out += [f @ m for f in _box(r, h, w, (r / 2, 0, 0))]
    return out


SHAPES = dict(
    beam=_prism(.13, 1, 4), plate=_box(.92, .92, .92), shaft=_prism(.07, 1, 8), wheel=_prism(.48, .14, 18) + _prism(.07, 1, 8),
    gear=_spokes(12, .5, .09, .2) + _prism(.4, .2, 16) + _prism(.07, 1, 8), pinion=_spokes(6, .24, .09, .3) + _prism(.17, .3, 8) + _prism(.07, 1, 8),
    crank=_prism(.07, 1, 8) + _box(.16, .1, .5, (0, .0, .2)) + _prism(.06, .5, 8, .2, 0, .4), paddle=_spokes(6, .5, .05, .7) + _prism(.07, 1, 8),
    handle=_prism(.05, .7, 8) + _prism(.05, .5, 8, .3, .3) + _box(.36, .07, .08, (.15, .1, 0)), hammer=_prism(.06, 1, 6) + _box(.5, .36, .36, (0, .25, 0)),
    blade=_spokes(16, .47, .16, .04) + _prism(.36, .04, 16) + _prism(.05, 1, 6), stone=_prism(.46, .42, 16) + _prism(.07, 1, 8),
    screw=_prism(.07, 1, 8) + _prism(.36, .06, 10, -.35) + _prism(.36, .06, 10, 0) + _prism(.36, .06, 10, .35), drum=_prism(.33, .8, 14) + _prism(.42, .06, 14, .42) + _prism(.42, .06, 14, -.42),
    vessel=_prism(.44, .7, 14) + _prism(.3, .92, 14), pipe=_prism(.16, 1, 10), valve=_prism(.14, 1, 10) + _prism(.3, .3, 6),
    piston=_prism(.32, .6, 14, -.2) + _prism(.07, 1, 8), grate=_box(.95, .3, .95, (0, -.3, 0)) + _prism(.3, .3, 6, .0),
    weight=_box(.7, .8, .7), spring=_prism(.28, .08, 10, -.4) + _prism(.28, .08, 10, -.13) + _prism(.28, .08, 10, .13) + _prism(.28, .08, 10, .4) + _prism(.05, 1, 6))


def picture(design, tax=None, title="", size=460):
    """tax: [120] axis each turning part uses (from measure()['tax'] / ['sax']); default the orient axis."""
    pt, o, m = (np.asarray(v) for v in (design.part, design.orient, design.mat))
    k = size / 9.
    im = Image.new("RGB", (size, size), (246, 243, 236))
    dr = ImageDraw.Draw(im)
    c30, s30 = np.cos(np.pi / 6), .5
    proj = lambda p: np.stack([(p[:, 0] - p[:, 2]) * c30 * k + size * .40, (p[:, 0] + p[:, 2]) * s30 * k * .9 - p[:, 1] * k + size * .56], 1)
    dr.polygon([tuple(q) for q in proj(np.array([[0, 0, 0], [6, 0, 0], [6, 0, 4], [0, 0, 4.]]))], fill=(214, 226, 230), outline=(180, 196, 202))
    for z in (.6, 2, 3.4):          # the river's way
        a, b = proj(np.array([[.3, 0, z], [5.7, 0, z]]))
        dr.line([tuple(a), tuple(b)], fill=(190, 208, 216), width=2)
    idx = sorted(np.argwhere(pt > 0).tolist(), key=lambda q: q[0] + q[1] + q[2])
    for x, y, z in idx:
        name = PARTS[pt[x, y, z]]
        ax = o[x, y, z] // 2 if tax is None or name not in ("handle", "crank") else int(np.asarray(tax)[x * 20 + y * 4 + z])
        sg = 1 - 2 * (o[x, y, z] % 2)
        if name in ("grate", "plate", "vessel", "weight"):
            ax, sg = 1, 1
        R = _turn(ax, sg)
        base = np.array(MATS.get(int(m[x, y, z]), (150, 120, 160)), float)
        faces = []
        for f in SHAPES[name]:
            q = f @ R.T
            n = np.cross(q[1] - q[0], q[2] - q[0])
            n = n / (np.linalg.norm(n) + 1e-9)
            n = n if n @ q.mean(0) >= 0 or name in ("handle", "crank", "paddle", "gear", "pinion") else -n
            faces.append((q.mean(0) @ np.array([1, 1.1, 1]), q, n))
        for _, q, n in sorted(faces, key=lambda t: t[0]):
            lit = .62 + .38 * abs(n @ SUN)
            col = (base * lit).astype(int)
            if name == "grate" and q.mean(0)[1] > -.16:
                col = np.array([232, 120, 40])
            dr.polygon([tuple(v) for v in proj(q + np.array([x + .5, y + .5, z + .5]))], fill=tuple(col), outline=tuple((base * .45).astype(int)))
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = None
    for i, line in enumerate(title.split("\n")):
        dr.text((10, 8 + 17 * i), line, fill=(50, 46, 40), font=font)
    return im


def sheet(items, cols=4, size=460):
    """items: [(design, tax, title)] -> one image."""
    rows = -(-len(items) // cols)
    out = Image.new("RGB", (cols * size, rows * size), (255, 255, 255))
    for i, (d, t, s) in enumerate(items):
        out.paste(picture(d, t, s, size), ((i % cols) * size, (i // cols) * size))
    return out
