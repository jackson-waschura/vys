"""Drawings: text slices for the terminal and a PNG sheet of slices."""
import numpy as np
from kindling.core.names import ORIENTS, PARTS

CODE = dict(zip(PARTS, ["  .  ", "beam ", "plate", "shaft", "WHEEL", "GEAR ", "pinio", "crank", "paddl", "HAND ", "HAMMR", "blade", "STONE",
                        "screw", "DRUM ", "vessl", "pipe ", "valve", "pistn", "GRATE", "weigh", "sprng"]))


def ascii_(d, names=None):
    """One panel per occupied z slice, y up, river running left to right; +x etc. is the orientation."""
    p, o = np.asarray(d.part), np.asarray(d.orient)
    zs = [z for z in range(p.shape[2]) if p[:, :, z].any()]
    xs = np.where(p.any((1, 2)))[0]
    ys = np.where(p.any((0, 2)))[0]
    out = ["   " + "   ".join(f"z={z}".ljust(8 * (xs[-1] - xs[0] + 1)) for z in zs)]
    for y in range(ys[-1], -1, -1):
        out.append(f"y{y} " + " | ".join("".join((CODE[PARTS[p[x, y, z]]] + (ORIENTS[o[x, y, z]] if p[x, y, z] else "  ")).ljust(8)
                                                for x in range(xs[0], xs[-1] + 1)) for z in zs))
    if names:
        m = np.asarray(d.mat)[p > 0]
        ids, k = np.unique(m, return_counts=True)
        out.append("   of " + ", ".join(f"{names[i]} x{c}" for i, c in sorted(zip(ids, k), key=lambda t: -t[1])))
    return "\n".join(out)


def _tint(props):
    from kindling.core.names import P
    p = props
    if p[P["energy"]] > 3:
        return (196, 150, 98) if p[P["fibrous"]] > .1 else (70, 64, 62)
    if p[P["conduct"]] > .5:
        return (208, 128, 78) if p[P["density"]] > 8000 else (120, 134, 150)
    return (168, 164, 154) if p[P["hardness"]] > 3 else (190, 142, 112)


def picture(items, path, props, cell=30, cols=2):
    """Each design as its z slices seen from the side; water is drawn under y=0 height, wind enters above."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(15)
    except TypeError:
        font = ImageFont.load_default()
    w1, h1 = 4 * (6 * cell + 14) + 20, 5 * cell + 66
    rows = (len(items) + cols - 1) // cols
    im = Image.new("RGB", (cols * w1, rows * h1), (247, 243, 234))
    g = ImageDraw.Draw(im)
    for n, (title, d, prof) in enumerate(items):
        ox, oy = (n % cols) * w1 + 14, (n // cols) * h1 + 8
        g.text((ox, oy), title, fill=(40, 36, 32), font=font)
        p, o, m = (np.asarray(x) for x in (d.part, d.orient, d.mat))
        om = np.asarray(prof.omega)
        for z in range(4):
            bx, by = ox + z * (6 * cell + 14), oy + 24
            g.rectangle([bx, by, bx + 6 * cell, by + 5 * cell], fill=(253, 251, 246), outline=(214, 206, 190))
            g.rectangle([bx, by + 4 * cell, bx + 6 * cell, by + 5 * cell], fill=(222, 235, 240))
            g.text((bx + 2, by + 5 * cell + 2), f"z={z}", fill=(130, 122, 110), font=font)
            for x in range(6):
                for y in range(5):
                    q = p[x, y, z]
                    if q:
                        block(g, bx + x * cell, by + (4 - y) * cell, cell, PARTS[q], o[x, y, z], _tint(props[m[x, y, z]]), abs(om[x, y, z]) > .05)
    im.save(path)


def block(g, x, y, s, part, ori, c, moving):
    e = (188, 60, 34) if moving else (62, 56, 50)          # moving parts are edged in red
    a, b = x + s / 2, y + s / 2
    r = lambda k: [a - s * k, b - s * k, a + s * k, b + s * k]
    ax, sg = ori // 2, 1 if ori % 2 == 0 else -1
    v = {0: (sg, 0), 1: (0, -sg), 2: (0, 0)}[ax]
    line = lambda w, k=.46: g.line([a - v[0] * s * k, b - v[1] * s * k, a + v[0] * s * k, b + v[1] * s * k], fill=c, width=w)
    round_ = ax == 2
    if part in ("wheel", "gear", "pinion", "stone", "drum", "shaft"):
        k = {"wheel": .47, "gear": .44, "pinion": .24, "stone": .45, "drum": .3, "shaft": .12}[part]
        if round_:
            g.ellipse(r(k), fill=c, outline=e, width=2)
            if part in ("gear", "pinion"):
                for t in np.arange(0, 6.28, .52):
                    g.line([a + np.cos(t) * s * k, b + np.sin(t) * s * k, a + np.cos(t) * s * (k + .06), b + np.sin(t) * s * (k + .06)], fill=e, width=2)
            if part == "wheel":
                g.line([a - s * k, b, a + s * k, b], fill=e); g.line([a, b - s * k, a, b + s * k], fill=e)
            g.ellipse(r(.06), fill=e)
        else:
            t = {"wheel": .1, "gear": .12, "pinion": .14, "stone": .16, "drum": .4, "shaft": .46}[part]
            box = [a - s * t, b - s * k, a + s * t, b + s * k] if ax == 0 else [a - s * k, b - s * t, a + s * k, b + s * t]
            g.rectangle(box, fill=c, outline=e, width=2)
    elif part == "beam":
        g.line([x + 3, y + s - 3, x + s - 3, y + 3], fill=c, width=4); g.rectangle([x + 2, y + 2, x + s - 2, y + s - 2], outline=c, width=2)
    elif part == "plate":
        g.rectangle([x + 1, y + 1, x + s - 1, y + s - 1], fill=c, outline=e)
    elif part == "paddle":
        g.rectangle([a - 3, y + 2, a + 3, y + s - 2], fill=c, outline=e); g.rectangle([x + 2, b - 3, x + s - 2, b + 3], fill=c, outline=e)
    elif part == "handle":
        g.line([a, y + 4, a, y + s - 4], fill=e, width=3); g.line([a, y + 5, x + s - 5, y + 5], fill=e, width=4)
    elif part == "hammer":
        g.line([a, y + 2, a, b], fill=e, width=3); g.rectangle([x + 4, b, x + s - 4, y + s - 3], fill=c, outline=e, width=2)
    elif part == "blade":
        g.polygon([(x + 3, b - 5), (x + s - 3, b - 5), (x + s - 8, b + 7), (x + 3, b + 3)], fill=c, outline=e)
    elif part == "screw":
        line(12)
        for k in (-.3, -.1, .1, .3):
            cx, cy = a + v[0] * s * k, b + v[1] * s * k
            g.line([cx - 7, cy + 4, cx + 7, cy - 4], fill=e, width=2)
    elif part == "vessel":
        g.rounded_rectangle([x + 2, y + 2, x + s - 2, y + s - 2], 7, fill=c, outline=e, width=2); g.line([x + 5, b, x + s - 5, b], fill=(70, 130, 170), width=2)
    elif part in ("pipe", "valve"):
        if round_:
            g.ellipse(r(.2), fill=(253, 251, 246), outline=c, width=4)
        line(9, .5)
        if part == "valve":
            pts = [(a + v[0] * 10 , b + v[1] * 10), (a - v[0] * 5 - v[1] * 8, b - v[1] * 5 - v[0] * 8), (a - v[0] * 5 + v[1] * 8, b - v[1] * 5 + v[0] * 8)]
            g.polygon(pts, fill=e) if not round_ else g.text((a - 4, b - 8), "+" if sg > 0 else "-", fill=e)
    elif part == "piston":
        g.rectangle([x + 3, y + 5, x + s - 3, y + s - 5], fill=(253, 251, 246), outline=c, width=3); line(5, .48)
        g.ellipse([a + v[0] * 11 - 3, b + v[1] * 11 - 3, a + v[0] * 11 + 3, b + v[1] * 11 + 3], fill=e)
    elif part == "grate":
        g.polygon([(x + 5, y + s - 8), (a - 4, y + 4), (a + 1, b), (a + 7, y + 7), (x + s - 5, y + s - 8)], fill=(232, 122, 40))
        g.rectangle([x + 2, y + s - 8, x + s - 2, y + s - 3], fill=c, outline=e)
    elif part == "weight":
        g.polygon([(x + 7, y + 6), (x + s - 7, y + 6), (x + s - 3, y + s - 3), (x + 3, y + s - 3)], fill=c, outline=e)
    elif part == "spring":
        q = [(x + 4 + i * (s - 8) / 6, b + (6 if i % 2 else -6)) for i in range(7)]
        g.line(q, fill=e, width=2)
    elif part == "crank":
        g.ellipse(r(.3), outline=c, width=5); g.line([a, b, a + v[0] * s * .45, b + v[1] * s * .45], fill=e, width=4)
