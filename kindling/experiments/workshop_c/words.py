"""Plain words and pictures. `describe` reads only the measured profile, never the shape of the design, so it cannot
flatter a machine with a name it has not earned."""
import numpy as np

from kindling.core.names import E, P, PARTS, PROBES
from .parts import BLOCK

_DO = dict(crush=("crushes", "t a week"), cut=("cuts", "t a week"), lift=("lifts water", "thousand m3-metres a week"),
           warm=("gives off", "kW of warmth"), haul=("pulls with", "kW"), press=("shapes", "t a week"),
           spin=("spins", "t of thread a week"))


def _num(x):
    if x >= 100:
        return f"{x:,.0f}"
    return f"{x:.2g}" if x < 10 else f"{x:.0f}"


def _stuff(props):
    try:
        from kindling.materials import describe_material      # fallback below while materials is being written
        return str(describe_material(np.asarray(props)))
    except Exception:
        p = np.asarray(props)
        w = ["heavy" if p[P["density"]] > 5000 else "light" if p[P["density"]] < 900 else "",
             "hard" if p[P["hardness"]] > 5 else "soft" if p[P["hardness"]] < 2.5 else "", "brittle" if p[P["toughness"]] < .15 else ""]
        kind = "metal" if p[P["conduct"]] > .5 else "stuff that burns" if p[P["energy"]] > 4 else "stone or earth"
        return "a " + " ".join([x for x in w if x] + [kind])


def describe(design, profile, mats) -> str:
    eff, temp, fuel, power = (np.asarray(a) for a in (profile.effect, profile.temp, profile.fuel, profile.power))
    crew, life, burst, mass = float(profile.crew), float(profile.life), float(profile.burst), np.asarray(profile.mass)
    if mass.sum() <= 0:
        return "Nothing at all."
    worth = eff / np.array([1., 1., 5., 5., 1., .1, 1., .05])
    say = []
    works = worth.max(1)
    if not bool(profile.ok) or (works.max() < 1e-3 and power.max() < 1):
        say.append("It does nothing useful.")
    else:
        best = int(works.argmax())
        for e in np.argsort(-worth[best], kind="stable")[:3]:
            v = eff[best, e]
            if worth[best, e] < max(.02, .03 * works.max()):
                continue
            if e == E["smelt"]:
                say.append(f"Brings {_num(v)} t a week to {temp[best]:.0f} C.")
            else:
                name = [k for k in E if E[k] == e][0]
                say.append(f"{_DO[name][0].capitalize()} {_num(v)} {_DO[name][1]}.")
        if not say and power.max() > 1:
            say.append("Turns, but does no work.")
        # What drives it, judged from where it works and where it stops.
        o = np.where(works > 0, works, power / 1e4)
        rate = lambda i: o[i] / max(o.max(), 1e-9)
        if rate(2) > 1.3 * rate(0) + .01:
            say.append("Needs a running river." if rate(0) < .05 else "Goes better in a running river.")
            if rate(1) < .02:
                say.append("A slow river will not move it.")
        if rate(4) > 1.3 * rate(0) + .01:
            say.append("Needs wind." if rate(0) < .05 else "Goes better in a strong wind.")
            if rate(3) < .02:
                say.append("Only a gale moves it.")
        if rate(0) > .05 and rate(6) < .5 * rate(0):
            say.append("Stops when the water freezes.")
        if power.max() >= 1:
            say.append(f"Up to {power.max() / 1e3:.1f} kW turns inside it." if power.max() >= 950 else f"Up to {_num(power.max())} W turns inside it.")
        if power[0] > 1 and crew < .5 and fuel[0] > 0:
            say.append("In still air and still water, with nobody pushing, the fire alone keeps it moving.")
    if crew >= .5:
        say.append(f"Takes {crew:.0f} {'person' if crew < 1.5 else 'people'} pushing.")
    if fuel.max() > 0:
        lo, hi = fuel.min(), fuel.max()
        say.append(f"Burns {_num(lo / 1e3)} t of fuel a week." if hi < 1.2 * lo else f"Burns {_num(lo / 1e3)} to {_num(hi / 1e3)} t of fuel a week, more in wind.")
    m = int(mass.argmax())
    say.append(f"Weighs {_num(mass.sum())} kg, mostly {_stuff(np.asarray(mats.props)[m])}.")
    say.append(f"Wears out in about {life / 52:.0f} years." if life > 104 else f"Lasts about {life:.0f} weeks.")
    if burst > .3:
        say.append("Very likely to burst.")
    elif burst > .003:
        say.append(f"Bursts about once in {1 / burst:.0f} weeks.")
    return " ".join(say)


CODE = dict(empty=" . ", beam="bem", plate="PLT", shaft="sha", wheel="WHL", gear="GEA", pinion="pin", crank="crk", paddle="pad",
            handle="hnd", hammer="HAM", blade="bla", stone="STO", screw="scr", drum="DRM", vessel="VES", pipe="pip", valve="val",
            piston="PIS", grate="FIR", weight="WGT", spring="spr")
ARROW = {0: "x>", 1: "x<", 2: "y^", 3: "yv", 4: "z>", 5: "z<"}


def draw(design, names=None) -> str:
    """Slices along the river (left to right is +x, up is up), one per z. Each block: part, orient, material."""
    p, o, m = (np.asarray(a) for a in (design.part, design.orient, design.mat))
    out = []
    for z in range(4):
        if not (p[:, :, z] > 0).any():
            continue
        out.append(f"z={z}")
        for y in range(4, -1, -1):
            if not (p[:, y:, z] > 0).any():
                continue
            row = []
            for x in range(6):
                a = PARTS[p[x, y, z]]
                mm = (names or {}).get(int(m[x, y, z]), str(int(m[x, y, z])))[:4]
                row.append(f"{CODE[a]}{ARROW[int(o[x, y, z])]}{mm:<4}" if p[x, y, z] else "    .    ")
            out.append(f" y{y} |" + " ".join(row))
    return "\n".join(out)


COLOR = dict(beam=(150, 112, 70), plate=(176, 160, 140), shaft=(120, 120, 128), wheel=(196, 150, 80), gear=(214, 170, 60),
             pinion=(236, 196, 90), crank=(150, 90, 130), paddle=(90, 150, 200), handle=(224, 120, 110), hammer=(90, 90, 100),
             blade=(200, 210, 220), stone=(130, 130, 120), screw=(80, 170, 170), drum=(170, 120, 60), vessel=(180, 110, 90),
             pipe=(110, 170, 150), valve=(60, 140, 110), piston=(120, 100, 190), grate=(230, 90, 40), weight=(70, 70, 80),
             spring=(170, 200, 90))


def picture(designs, path, titles=None, cols=3, cell=46):
    """PNG sheet of oblique block drawings with part codes. Needs pillow (a dev dependency)."""
    from PIL import Image, ImageDraw
    w, h = int(cell * 9.2), int(cell * 7.6)
    rows = -(-len(designs) // cols)
    img = Image.new("RGB", (w * cols, h * rows), (246, 242, 234))
    dr = ImageDraw.Draw(img)
    for i, d in enumerate(designs):
        ox, oy = (i % cols) * w + 14, (i // cols) * h + h - 24
        p, o = np.asarray(d.part), np.asarray(d.orient)
        s = cell * .5
        base = lambda x, y, z: (ox + x * cell + (3 - z) * -0 + z * s, oy - y * cell - z * s * .55)
        dr.polygon([base(0, 0, 0), base(6, 0, 0), base(6, 0, 4), base(0, 0, 4)], fill=(206, 222, 228))
        for z in range(3, -1, -1):
            for y in range(5):
                for x in range(6):
                    if p[x, y, z] == 0:
                        continue
                    n = PARTS[p[x, y, z]]
                    c = COLOR[n]
                    sh = lambda f: tuple(int(min(255, v * f)) for v in c)
                    a, b, c1, d1 = base(x, y, z), base(x + 1, y, z), base(x + 1, y + 1, z), base(x, y + 1, z)
                    e, f, g = base(x, y + 1, z + 1), base(x + 1, y + 1, z + 1), base(x + 1, y, z + 1)
                    dr.polygon([d1, c1, f, e], fill=sh(1.15), outline=(40, 36, 30))
                    dr.polygon([b, c1, f, g], fill=sh(.75), outline=(40, 36, 30))
                    dr.polygon([a, b, c1, d1], fill=sh(1.), outline=(40, 36, 30))
                    dr.text((d1[0] + 3, d1[1] + 4), n[:6], fill=(20, 18, 16))
                    dr.text((d1[0] + 3, d1[1] + 18), ARROW[int(o[x, y, z])], fill=(20, 18, 16))
        if titles:
            for k, line in enumerate(titles[i].split("\n")):
                dr.text((ox, (i // cols) * h + 4 + 13 * k), line, fill=(20, 18, 16))
    img.save(path)
    return path


assert len(PROBES) == 8 and BLOCK > 0
