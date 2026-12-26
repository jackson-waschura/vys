"""Write a synthetic recording in the exact format of docs/CONTRACTS.md, so the viewer can be built and tested
without a simulation. Nothing in it is a simulation result: histories, machines and numbers are made up here.

    .venv/bin/python tools/fake_recording.py [--out runs/fake] [--n-face 48] [--frames 400] [--seed 7]

Also writes check.json (samples and hashes) that tests compare with what the JavaScript decoder produces.
"""
import argparse
import gzip
import hashlib
import heapq
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from kindling.core import config as K  # noqa: E402
from kindling.core import names as N  # noqa: E402
from kindling.core.grid import make_grid  # noqa: E402

SPF = 13                       # steps per frame
PER_CHUNK = 16
YEAR_SCALE = 10.0              # one climate year = 40 frames: long summers, long winters
TILT = 34.0
FIELDS = [("temp", -60, 50, False), ("snow", 1, 2000, True), ("ice", 0, 1, False), ("moist", 0, 1, False),
          ("forest", 0, 1, False), ("farm", 0, 1, False), ("dirt", 0, 1, False), ("ash", 0, 1, False),
          ("road", 0, 1, False), ("people", .01, 400, True), ("folk", 0, 1, False), ("power", .01, 5000, True),
          ("flowgoods", .01, 2000, True)]
SITE_FIELDS = ["uid", "cell", "pop", "folk", "root_uid", "head_uid", "fed", "warm", "power",
               *[f"{k}{i}" for i in range(6) for k in "dn"], *[f"{k}{i}" for i in range(6) for k in "lt"]]
PERSON_FIELDS = ["uid", "cell", "site_uid", "job", "health", "leader_uid", "rank", "folk", "age_years", "fame"]
P, E = N.PART, N.E
CLAY, FLUX, COPPER, IRON, COAL, STONE = 4, 5, 6, 7, 8, 9          # mineral slots, this planet
BRONZE, PIG, BRICK, ROPE = 16, 17, 18, 19


# ---- noise and terrain --------------------------------------------------------------------------------------

def noise3(p, rng):
    """Smooth value noise in [-1, 1] at points p [K,3]."""
    t = rng.uniform(-1, 1, (32, 32, 32))
    q = np.floor(p).astype(int)
    f = p - q
    f = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = np.prod(np.where([dx, dy, dz], f, 1 - f), axis=-1)
                out = out + w * t[(q[:, 0] + dx) % 32, (q[:, 1] + dy) % 32, (q[:, 2] + dz) % 32]
    return out


def fbm(xyz, rng, freq, octaves, gain=.5, ridged=False):
    s, a, out = 0, 1.0, 0
    for _ in range(octaves):
        v = noise3(xyz * freq + rng.uniform(0, 100, 3), rng)
        out = out + a * ((1 - 2 * np.abs(v)) if ridged else v)
        s += a
        a *= gain
        freq *= 2.03
    return out / s


def terrain(g, rng):
    xyz = np.asarray(g.xyz, float)
    C = len(xyz)
    warp = xyz + .22 * np.stack([fbm(xyz, rng, 2.2, 3) for _ in range(3)], 1)
    seeds = rng.normal(size=(9, 3))
    seeds /= np.linalg.norm(seeds, axis=1, keepdims=True)
    near = np.sort(warp @ seeds.T, axis=1)
    plate = np.argmax(warp @ seeds.T, axis=1)
    edge = np.exp(-((near[:, -1] - near[:, -2]) / .09) ** 2)         # 1 on plate borders
    base = fbm(warp, rng, 1.5, 6, .52) + .45 * rng.uniform(-1, 1, 9)[plate]
    ridge = fbm(warp, rng, 3.4, 5, .55, ridged=True)
    h = base + edge * (.25 + .75 * np.clip(ridge, 0, 1)) * 1.15
    h -= np.quantile(h, .56)                                         # 56 % sea
    land = h > 0
    h = np.where(land, 4200 * (np.maximum(h, 0) / h.max()) ** 1.35 + 12, 5200 * h / -h.min())
    h += np.where(land, 130 * fbm(xyz, rng, 9, 4) * np.clip(h / 400, 0, 1), 0)
    return np.where(land, np.maximum(h, 4), np.minimum(h, -6)), plate, edge


def rivers(h, moist, g):
    """Priority flood from the sea so every land cell drains; then pass water down."""
    nbr, C = np.asarray(g.nbr), len(h)
    down, level, seen = np.arange(C), h.copy(), h <= 0
    heap = [(float(h[c]), int(c)) for c in np.nonzero(seen)[0] if (h[nbr[c]] > 0).any()]
    heapq.heapify(heap)
    order = []
    while heap:
        z, c = heapq.heappop(heap)
        for m in nbr[c]:
            if not seen[m]:
                seen[m] = True
                level[m], down[m] = max(h[m], z + .1), c
                order.append(int(m))
                heapq.heappush(heap, (float(level[m]), int(m)))
    q = np.where(h > 0, moist ** 2 * np.asarray(g.area) * .02, 0)
    for c in reversed(order):
        q[down[c]] += q[c]
    return down, np.where(h > 0, q, 0)


def spread(x, nbr, k=1, a=.5):
    for _ in range(k):
        x = x * (1 - a) + a * x[nbr].mean(1)
    return x


# ---- names --------------------------------------------------------------------------------------------------

def namer(rng):
    A = ["k", "t", "s", "m", "n", "r", "v", "l", "d", "br", "th", "sh", "h", "y", "g", "p"]
    V = ["a", "e", "i", "o", "u", "ae", "io", "ou"]
    Z = ["", "n", "r", "l", "s", "th", "m", "sk", "nd"]
    used = set()

    def make(k=2):
        while True:
            s = "".join(rng.choice(A) + rng.choice(V) for _ in range(k)) + rng.choice(Z)
            if s not in used and 3 < len(s) < 10:
                used.add(s)
                return s.capitalize()
    return make


# ---- machines: placed by hand here because there is no inventor yet -------------------------------------------

class Box:
    """6 x 5 x 4 blocks: x along the river, y up, z across."""

    def __init__(self):
        self.a = {k: np.zeros(K.DESIGN_SHAPE, np.float32) for k in ("part", "orient", "mat", "omega")}
        self.a["part"] = self.a["part"].astype(int)

    def put(self, x, y, z, part, orient="+x", mat=K.WOOD, omega=0.0):
        a = self.a
        a["part"][x, y, z], a["orient"][x, y, z] = P[part], N.ORIENTS.index(orient)
        a["mat"][x, y, z], a["omega"][x, y, z] = mat, omega
        return self

    def frame(self, x0, x1, mat=K.WOOD, top=3):
        """Two trestles: posts at both sides, a sill between."""
        for x in range(x0, x1 + 1):
            self.put(x, 0, 0, "beam", "+x", mat).put(x, 0, 3, "beam", "+x", mat)
        for x in (x0, x1):
            for y in range(1, top):
                for z in (0, 3):
                    if not self.a["part"][x, y, z]:
                        self.put(x, y, z, "beam", "+y", mat)
        return self


def water_mill(w=1.6, metal=K.WOOD, stones=1, k=1):
    b = Box().frame(0, 5, STONE if k else K.WOOD)
    for z in (1, 2):                                                   # wheel in the stream on a cross axle
        b.put(1, 2, z, "wheel", "+z", K.WOOD, w)
        b.put(0, 2, z, "paddle", "+z", K.WOOD, w).put(2, 2, z, "paddle", "+z", K.WOOD, w)
        b.put(1, 1, z, "paddle", "+z", K.WOOD, w).put(1, 3, z, "paddle", "+z", K.WOOD, w)
    b.put(1, 2, 0, "shaft", "+z", metal, w).put(1, 2, 3, "gear", "+z", metal, w)
    b.put(2, 2, 3, "pinion", "+z", metal, -3 * w).put(3, 2, 3, "shaft", "+x", metal, -3 * w)
    b.put(4, 2, 3, "shaft", "+z", metal, -3 * w)
    for i in range(stones):
        b.put(4, 1 + i, 2, "stone", "+y", STONE, 3 * w)
    return b.put(4, 1, 1, "vessel", "+y", CLAY).put(4, 4, 2, "plate", "+y").put(4, 3, 2, "vessel", "+y", K.WOOD)


def trip_hammer(w=1.2, metal=IRON, n=2):
    b = Box().frame(0, 5)
    for z in (1, 2):
        b.put(0, 2, z, "paddle", "+z", K.WOOD, w).put(1, 2, z, "wheel", "+z", K.WOOD, w).put(1, 1, z, "paddle", "+z", K.WOOD, w)
        b.put(1, 3, z, "paddle", "+z", K.WOOD, w)
    b.put(1, 2, 3, "gear", "+z", metal, w).put(2, 2, 3, "gear", "+z", metal, -w)
    for i in range(n):
        x = 3 + i
        b.put(x, 3, 2, "crank", "-y", metal, w).put(x, 2, 2, "hammer", "-y", metal, w).put(x, 0, 2, "plate", "+y", STONE)
        b.put(x, 3, 3, "shaft", "+x", metal, w)
    return b.put(2, 3, 3, "shaft", "+x", metal, w)


def windmill(w=1.1, kind="screw", metal=K.WOOD):
    b = Box().frame(1, 4, top=5)
    for z in (0, 1, 2, 3):
        b.put(0, 3, z, "paddle", "+x", K.FIBRE, w)
    b.put(0, 4, 1, "paddle", "+x", K.FIBRE, w).put(0, 4, 2, "paddle", "+x", K.FIBRE, w)
    b.put(0, 2, 1, "paddle", "+x", K.FIBRE, w).put(0, 2, 2, "paddle", "+x", K.FIBRE, w)
    b.put(1, 3, 1, "shaft", "+x", metal, w).put(2, 3, 1, "gear", "+x", metal, w).put(2, 3, 2, "pinion", "+x", metal, -2.6 * w)
    b.put(3, 3, 2, "shaft", "+x", metal, -2.6 * w)
    for y in range(0, 3):
        if kind == "screw":
            b.put(3, y, 2, "screw", "+y", metal, -2.6 * w)
        else:
            b.put(3, y, 2, "shaft" if y else "stone", "+y", STONE if not y else metal, -2.6 * w)
    if kind == "screw":
        b.put(4, 2, 2, "pipe", "+x", CLAY).put(5, 2, 2, "vessel", "+y", CLAY)
    return b


def furnace(w=0.0, bellows=True, brick=CLAY, tall=1):
    b = Box()
    for x in range(1, 4):
        for z in range(0, 3):
            for y in range(0, 2 + tall):
                if (x, z) != (2, 1):
                    b.put(x, y, z, "plate", "+x" if x != 2 else "+z", brick)
    b.put(2, 0, 1, "grate", "+y", IRON).put(2, 1, 1, "vessel", "+y", brick)
    b.put(2, 2, 1, "pipe", "+y", brick).put(2, 3, 1, "pipe", "+y", brick)
    if bellows:
        b.put(4, 0, 1, "piston", "-x", K.MEAT, w).put(5, 0, 1, "crank", "-x", K.WOOD, w)
        b.put(5, 1, 1, "handle" if w < 2.5 else "wheel", "+z", K.WOOD, w).put(3, 0, 1, "pipe", "-x", CLAY)
    return b


def fire_engine(w=3.0, metal=BRONZE):
    b = furnace(bellows=False, brick=BRICK)
    b.put(2, 2, 1, "vessel", "+y", metal).put(2, 3, 1, "pipe", "+y", metal).put(3, 3, 1, "valve", "+x", metal)
    b.put(4, 3, 1, "piston", "-y", metal, w).put(4, 2, 1, "crank", "-y", PIG, w).put(4, 1, 1, "shaft", "+z", PIG, w)
    b.put(4, 1, 2, "shaft", "+z", PIG, w).put(4, 1, 3, "wheel", "+z", PIG, w)
    b.put(5, 1, 1, "drum", "+z", K.WOOD, w).put(5, 1, 2, "drum", "+z", K.WOOD, w)
    b.put(4, 0, 0, "beam", "+x", K.WOOD).put(5, 0, 0, "beam", "+x", K.WOOD).put(4, 0, 3, "beam", "+x", K.WOOD).put(5, 0, 3, "beam", "+x")
    return b


def hand_crank(tool="stone", w=2.0, metal=K.WOOD):
    b = Box().frame(1, 4, top=3)
    b.put(0, 2, 1, "handle", "+x", K.WOOD, w).put(1, 2, 1, "shaft", "+x", metal, w).put(2, 2, 1, "gear", "+x", metal, w)
    b.put(2, 2, 2, "pinion", "+x", metal, -3 * w).put(3, 2, 2, "shaft", "+x", metal, -3 * w)
    return b.put(4, 2, 2, tool, "+x", STONE if tool == "stone" else metal, -3 * w)


def saw(w=1.5, metal=IRON):
    b = water_mill(w, metal, 0, 0)
    b.a["part"][4] = 0
    b.put(4, 2, 3, "shaft", "+x", metal, -3 * w).put(5, 2, 3, "crank", "-y", metal, -3 * w)
    b.put(5, 1, 3, "blade", "-y", metal, -3 * w).put(4, 0, 2, "beam", "+x").put(5, 0, 2, "beam", "+x")
    return b.put(4, 0, 1, "plate", "+y").put(5, 0, 1, "plate", "+y").put(4, 1, 0, "beam", "+y")


# (builder, effect, strength, what drives it, name, sentence)
DESIGNS = [
    (lambda: hand_crank("stone"), "crush", 2, "crew", "turning stone", "Two people turn a small stone that grinds grain."),
    (lambda: hand_crank("drum"), "haul", 1, "crew", "rope winder", "A cranked drum that winds rope and drags loads."),
    (lambda: furnace(1.2), "smelt", .8, "fire", "clay fire-box", "A clay box with a hand bellows. Hot enough for soft red ore."),
    (lambda: water_mill(1.2), "crush", 9, "water", "river stone", "A wheel in the river turns one grinding stone through wooden gears."),
    (lambda: hand_crank("stone", 3.0, COPPER), "spin", .6, "crew", "thread wheel", "Quick wooden gearing twists fibre into thread."),
    (lambda: windmill(1.0, "stone"), "crush", 7, "wind", "wind stone", "Cloth sails turn a stone. Useless on still days."),
    (lambda: water_mill(1.6, COPPER, 2), "crush", 16, "water", "double river stone", "The river stone with metal teeth and a second stone above."),
    (lambda: windmill(1.3, "screw"), "lift", 14, "wind", "sail screw", "Sails turn a tall screw that lifts water onto dry fields."),
    (lambda: trip_hammer(1.0, COPPER, 1), "press", 5, "water", "river fist", "A water wheel lifts a hammer and lets it fall."),
    (lambda: furnace(3.0, tall=2), "smelt", 3, "fire", "tall fire", "A taller stack draws its own air. Runs hotter."),
    (lambda: saw(1.5), "cut", 11, "water", "river saw", "A cranked blade goes up and down through a log."),
    (lambda: trip_hammer(1.4, IRON, 3), "crush", 24, "water", "three fists", "Three hammers on one axle break ore small."),
    (lambda: hand_crank("screw", 2.2, BRONZE), "lift", 3, "crew", "hand screw", "A screw in a trough. Slow, but it works in winter."),
    (lambda: furnace(3.5, brick=BRICK, tall=2), "smelt", 7, "fire", "brick throat", "Fired brick lets the fire get hot enough for iron."),
    (lambda: water_mill(2.1, PIG, 2), "spin", 5, "water", "river spinner", "Fast iron gears spin thread day and night."),
    (lambda: windmill(1.6, "screw", BRONZE), "lift", 26, "wind", "storm screw", "A strong sail screw that survives high wind."),
    (lambda: fire_engine(2.6), "haul", 18, "fire", "breathing drum", "Steam pushes a piston that winds a drum. Needs no river."),
    (lambda: saw(2.2, PIG), "cut", 21, "water", "iron river saw", "The river saw rebuilt in iron, twice as quick."),
    (lambda: fire_engine(4.0, PIG), "haul", 42, "fire", "iron breather", "The breathing drum in iron. Stronger, and it sometimes bursts."),
    (lambda: trip_hammer(2.0, PIG, 3), "press", 28, "water", "plate beater", "Beats hot metal into sheet."),
]


def works(drive, probe):
    v, wind, temp = N.PROBES[probe]
    if drive == "water":
        return min(v / 2.5, 1.0) if temp > 0 else 0.0
    if drive == "wind":
        return min((wind / 14) ** 2 * 2, 1.0) if wind > 2 else 0.0
    return 1.0


# ---- the made-up history --------------------------------------------------------------------------------------

def generate(out, n_face=48, frames=400, seed=7):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.bin"):
        f.unlink()
    rng = np.random.default_rng(seed)
    g = make_grid(n_face)
    nbr, xyz, lat, area = np.asarray(g.nbr), np.asarray(g.xyz, float), np.asarray(g.lat), np.asarray(g.area)
    C, ncell = n_face * n_face * 6, n_face / 48
    h, plate, edge = terrain(g, rng)
    land = h > 0
    coast = spread(land.astype(float), nbr, int(14 * ncell))
    moist0 = np.clip(.55 + .5 * fbm(xyz, rng, 2.4, 4) - .55 * (coast - .4) + .25 * np.cos(lat * 3), .02, 1)
    down, flow = rivers(h, moist0, g)
    river = np.where(flow > 0, np.clip(255 * np.log1p(flow) / np.log1p(flow.max()), 0, 255), 0)
    river[river < 60] = 0
    moist0 = np.clip(moist0 + .25 * spread((river > 90).astype(float), nbr, 2), 0, 1)
    ore = np.clip(fbm(xyz, rng, 5, 3) * 1.6 + edge * .5, 0, 1) * land

    # events and lookups filled while time runs
    events, sites, cast = [], [], {}
    make_site, make_person = namer(rng), namer(rng)
    uid = {"p": 1000, "s": 1}

    def event(frame, kind, cell, a=-1, b=-1, mag=.5, score=.5, title="", text="", causes=(), **kw):
        e = dict(id=len(events), step=int(frame * SPF + rng.integers(0, SPF)), frame=int(frame), kind=N.EV[kind], cell=int(cell),
                 a=int(a), b=int(b), mag=round(float(mag), 3), score=round(float(score), 3), title=title, text=text,
                 uid=int(kw.get("uid", -1)), design=int(kw.get("design", -1)), site_uid=int(kw.get("site", -1)), causes=[int(c) for c in causes])
        events.append(e)
        return e["id"]

    def person(site, frame, age=None, mum=-1):
        u = uid["p"]
        uid["p"] += 1
        age = rng.integers(16, 45) if age is None else age
        p = dict(uid=u, site=site, folk=site["folk"], born=int(frame * SPF - age * 52), died=None, name=make_person(),
                 mum=int(mum), temper=rng.normal(0, .45, 8).clip(-1, 1).round(2).tolist(), fame=0.0, job=int(rng.choice([1, 1, 2, 3, 4, 5, 6, 7, 8])),
                 span=int(rng.integers(50, 78)), health=.8 + .2 * rng.random())
        site["cast"].append(p)
        cast[u] = p
        return p

    def die(p, frame):
        p["died"] = int(frame * SPF)
        p["site"]["cast"].remove(p)

    def found(cell, folk, frame, mother=None, pop=60):
        s = dict(uid=uid["s"], cell=int(cell), folk=folk, founded=frame, ended=None, pop=float(pop), mother=mother, name=make_site(),
                 cast=[], head=None, machines=[], links=[], fed=1.0, warm=1.0, power=0.0, root=mother["root"] if mother else None, boom=float(rng.lognormal(0, .7)))
        uid["s"] += 1
        s["root"] = s["root"] or s
        s["head"] = person(s, frame)
        for _ in range(int(rng.integers(3, 8))):
            person(s, frame)
        road_to(s)
        sites.append(s)
        return s

    def road_to(s):
        """Cheapest way to up to three near sites. Marks roads later, as traffic grows."""
        near = [q for q in sites if q["ended"] is None and xyz[q["cell"]] @ xyz[s["cell"]] > np.cos(.42)]
        near.sort(key=lambda q: -(xyz[q["cell"]] @ xyz[s["cell"]]))
        for q in near[:3]:
            if len(q["links"]) >= 6 or len(s["links"]) >= 6:
                continue
            path = route(s["cell"], q["cell"])
            if path:
                tr = float(rng.lognormal(1.2, .8))
                s["links"].append([q, tr, path])
                q["links"].append([s, tr * .7, path])

    def route(a, b):
        cost = {a: 0.0}
        back, heap, tgt = {}, [(0.0, a)], xyz[b]
        while heap and len(cost) < 1500 * ncell ** 2:
            _, c = heapq.heappop(heap)
            if c == b:
                p = [c]
                while c != a:
                    c = back[c]
                    p.append(c)
                return p
            for m in nbr[c]:
                m = int(m)
                step = 1 + abs(h[m] - h[c]) / 120 + (6 if not land[m] else 0)
                if cost[c] + step < cost.get(m, 1e9):
                    cost[m] = cost[c] + step
                    back[m] = c
                    heapq.heappush(heap, (cost[m] + np.arccos(min(1, xyz[m] @ tgt)) / (np.pi / 2 / n_face), m))
        return None

    warmth = 28 * np.cos(lat) ** 1.3 - 14 - np.maximum(h, 0) * .0062
    good = np.where(land & (h < 1500), moist0 * .5 + (river > 80) * .5 + np.clip(warmth + 12, 0, 25) / 25 + rng.uniform(0, .25, C), 0)
    good *= warmth > -8
    # starting places: far apart, good land
    starts, score = [], good.copy()
    for _ in range(6):
        c = int(np.argmax(score))
        starts.append(c)
        score *= 1 - np.exp(-((1 - xyz @ xyz[c]) / .18) ** 2)
    hues = (np.array([.03, .56, .12, .38, .74, .90]) + rng.uniform(-.015, .015, 6)) % 1
    begin = np.array([0, 0, 0, 6, 14, 24])
    invented = {}                      # design index -> (frame, site, person)
    knows = [set() for _ in starts]
    names_of_folk = [make_site() for _ in starts]
    folk_id = {float(q): i for i, q in enumerate(hues)}
    land_files, land_edit = [], None

    forest = np.clip(spread(moist0 * 1.3 - .25, nbr, 1), 0, 1) * land * (warmth > -11)
    snow, ice, ash, dirt, road, farm = (np.zeros(C) for _ in range(6))
    people_folk = np.zeros(C)
    chunks, prev, block, check = [], None, b"", {"frames": {}, "tables": {}}
    summary = dict(pop=[], sites=[], machines=[])
    hashes, samples = {}, []
    quakes = {int(f) for f in np.linspace(18, frames - 12, 9)}
    volcano = int(np.argmax(np.where(land, edge * h, 0)))
    first_people = False
    design_plan = {int(6 + (frames - 40) * (i / len(DESIGNS)) ** 1.05): i for i in range(len(DESIGNS))}
    best_pop = 0
    causes_next = {}

    def write_land(frame):
        path = f"land_{len(land_files):05d}.bin"
        (out / path).write_bytes(gzip.compress(np.round(h).astype("<i2").tobytes() + plate.astype(np.uint8).tobytes()
                                               + river.astype(np.uint8).tobytes(), 6, mtime=0))
        land_files.append(dict(frame=frame, path=path))
    write_land(0)

    for f in range(frames):
        step = f * SPF
        year = 2 * np.pi * step / (52 * YEAR_SCALE)
        decl = np.radians(TILT) * np.sin(year)
        # insolation-like seasonal swing, damped by the sea
        swing = np.clip(np.cos(lat - decl), 0, 1) - np.cos(lat) * np.cos(decl)
        temp = warmth + swing * 34 * (.35 + .65 * coast) + 1.5 * rng.normal() - 6 * ash
        snow = np.clip(snow + np.where(temp < 0, moist0 * 60, -np.clip(temp, 0, 30) * 22), 0, 1900) * land
        ice = np.clip(ice * .6 + .4 * np.clip(-(temp + np.where(land, 0, 5)) / 8, 0, 1), 0, 1)
        moist = np.clip(moist0 + .12 * np.cos(year * 1 + lat * 3) - .01 * np.clip(temp - 22, 0, 20), 0, 1) * land

        # --- natural happenings
        if f in quakes and f != 210:
            c = int(rng.choice(np.nonzero(land)[0], p=(edge * land + 1e-6)[land] / (edge * land + 1e-6)[land].sum()))
            hit = [s for s in sites if s["ended"] is None and xyz[s["cell"]] @ xyz[c] > np.cos(.12)]
            q = event(f, "quake", c, mag=.5, score=.35 + .1 * len(hit), title="The ground shook",
                      text=f"A quake broke the crust. {len(hit)} settlements felt it.")
            for s in hit:
                s["pop"] *= .82
                causes_next[s["uid"]] = q
        if f in (210, 300):
            q = event(f, "eruption", volcano, mag=.9, score=.95, title="The mountain opened",
                      text="Ash hid the sun for two years and a new cone stands where the ridge was.")
            d = np.arccos(np.clip(xyz @ xyz[volcano], -1, 1))
            ash = np.maximum(ash, np.exp(-(d / .35) ** 2))
            h = np.where(land, h + 900 * np.exp(-(d / .06) ** 2) * (1 + .3 * fbm(xyz, rng, 9, 2)), h)
            forest *= 1 - np.exp(-(d / .12) ** 2)
            write_land(f)
            for s in sites:
                if s["ended"] is None and xyz[s["cell"]] @ xyz[volcano] > np.cos(.22):
                    causes_next[s["uid"]] = q
                    s["pop"] *= .55
        ash = spread(ash, nbr, 2, .45) * .90
        if f % 57 == 40:
            c = int(rng.choice(np.nonzero(forest > .5)[0]))
            d = np.arccos(np.clip(xyz @ xyz[c], -1, 1))
            forest *= 1 - .9 * np.exp(-(d / .07) ** 2)
            ash = np.maximum(ash, .6 * np.exp(-(d / .06) ** 2))
            event(f, "fire", c, mag=.4, score=.3, title="Forest fire", text="Dry woods burned for a season.")

        # --- founders
        for i, c in enumerate(starts):
            if f == begin[i]:
                s = found(c, float(hues[i]), f, pop=90)
                s["fi"] = i
                e = event(f, "first_people", c, s["head"]["uid"], s["uid"], .8, .7, f"The {names_of_folk[i]} settle at {s['name']}",
                          f"{s['head']['name']} led ninety people to {s['name']}, where the river leaves the hills.", uid=s["head"]["uid"], site=s["uid"])
                s["root_event"] = e
        alive = [s for s in sites if s["ended"] is None]

        # --- inventions, spreading by folk and later across borders
        if f in design_plan:
            i = design_plan[f]
            s = max(alive, key=lambda q: q["pop"] * q["boom"] * rng.random())
            who = person(s, f)
            who["job"], who["fame"] = N.J["invent"], .5 + .02 * i
            invented[i] = (f, s, who)
            knows[s["fi"]].add(i)
            s["machines"].insert(0, [i, 1])
            par = [j for j in invented if j != i and DESIGNS[j][1] == DESIGNS[i][1]][-1:]
            because = [e["id"] for e in events if e["design"] in par and e["kind"] == N.EV["invention"]][-1:]
            nm = DESIGNS[i][4]
            novel = not par
            event(f, "invention", s["cell"], i, who["uid"], .5 + .02 * i, .55 + .02 * i, f"{who['name']} of {s['name']} made the {nm}",
                  DESIGNS[i][5], because, uid=who["uid"], design=i, site=s["uid"])
            if novel:
                event(f, "first_of_kind", s["cell"], i, who["uid"], .8, .8, f"Nothing like it before: the {nm}",
                      f"The first machine anywhere to {DESIGNS[i][1]} this way.", [len(events) - 1], uid=who["uid"], design=i, site=s["uid"])
        if f % 5 == 0:
            for a in range(len(starts)):
                for b in range(len(starts)):
                    if knows[a] - knows[b] and rng.random() < .06:
                        knows[b].add(int(rng.choice(sorted(knows[a] - knows[b]))))

        # --- each settlement
        total = 0
        for s in alive:
            c = s["cell"]
            t, wet = temp[c], moist[c]
            tech = 1 + .22 * len(s["machines"]) * np.mean([m[1] for m in s["machines"]] or [0]) ** .5
            cap = 130 * good[c] * tech * s["boom"] + 40
            s["fed"] = float(np.clip(s["fed"] * .5 + .5 * (cap / max(s["pop"], 1) * (1.15 if t > 4 else .8) - .3 * ash[c]), .1, 1))
            s["warm"] = float(np.clip(s["warm"] * .6 + .4 * np.clip(1.15 + t / 45 + .05 * len(s["machines"]), .1, 1), 0, 1))
            growth = .035 * (1 - s["pop"] / cap) * s["fed"] - .02 * (1 - s["warm"])
            s["pop"] = max(0, s["pop"] * (1 + np.clip(growth, -.12, .06)))
            s["power"] = 0.0
            for m in s["machines"]:
                drive = DESIGNS[m[0]][3]
                run = {"water": min(1, river[c] / 160) * (1 - ice[c]), "wind": .6, "fire": .9, "crew": .5}[drive]
                m[1] = max(1, min(m[1] + (rng.random() < .1), 1 + s["pop"] / 60))
                s["power"] += m[1] * run * DESIGNS[m[0]][2] * .9
            if f % 6 == s["uid"] % 6 and len(s["machines"]) < 6:
                can = [i for i in knows[s["fi"]] if i not in [m[0] for m in s["machines"]] and not (DESIGNS[i][3] == "water" and river[c] < 70)]
                if can and rng.random() < .4:
                    i = int(rng.choice(can))
                    s["machines"].append([i, 1])
                    if rng.random() < .04:
                        event(f, "machine_built", c, i, s["uid"], .3, .2, f"{s['name']} built a {DESIGNS[i][4]}", DESIGNS[i][5], design=i, site=s["uid"])
            if len(s["machines"]) >= 5 and rng.random() < .01:
                i, _ = s["machines"].pop(0)
                if rng.random() < .3 and DESIGNS[i][3] == "fire":
                    event(f, "machine_burst", c, i, s["uid"], .5, .5, f"A {DESIGNS[i][4]} burst at {s['name']}", "The vessel gave way. Four people died.",
                          design=i, site=s["uid"])
            ring = nbr[c]
            forest[c] *= .975
            forest[ring] *= .99
            dirt[c] = min(1, dirt[c] + s["power"] * 2e-5 + s["pop"] * 2e-6)
            # the notable people of the place
            for p in list(s["cast"]):
                age = (step - p["born"]) / 52
                if age > p["span"]:
                    head = p is s["head"]
                    die(p, f)
                    person(s, f, age=16, mum=p["uid"])
                    if head:
                        old, s["head"] = p, max(s["cast"], key=lambda q: q["fame"] + rng.random() * .3)
                        s["head"]["fame"] += .1
                        if s["pop"] > 900 and rng.random() < .12:
                            d = event(f, "leader_dies", c, old["uid"], s["uid"], .4, .35, f"{old['name']} died", f"{old['name']} had led {s['name']}.",
                                      uid=old["uid"], site=s["uid"])
                            event(f, "leader_rises", c, s["head"]["uid"], s["uid"], .4, .4, f"{s['head']['name']} now leads {s['name']}",
                                  f"Most people followed {old['name']}'s closest helper.", [d], uid=s["head"]["uid"], site=s["uid"])
            if s["head"] not in s["cast"]:
                s["head"] = s["cast"][0]
            s["head"]["fame"] = min(1, s["head"]["fame"] + .002)
            # daughters
            if f % 3 == s["uid"] % 3 and s["pop"] > 170 and len(alive) < 230 and rng.random() < .10:
                near = np.nonzero((xyz @ xyz[c] > np.cos(.16)) & (good > .5))[0]
                taken = np.array([q["cell"] for q in alive])
                gap = np.cos(rng.choice([.036, .05, .085, .12]))         # clusters and lonely places, not a lattice
                near = [int(k) for k in near if (xyz[taken] @ xyz[k]).max() < gap]
                if near:
                    k = max(near, key=lambda q: good[q] + .5 * rng.random())
                    d = found(k, s["folk"], f, s, 35)
                    d["fi"] = s["fi"]
                    d["machines"] = [[m[0], 1] for m in s["machines"] if DESIGNS[m[0]][3] != "water" or river[k] > 70][:2]
                    s["pop"] -= 35
                    if d["uid"] % 7 == 0:
                        event(f, "site_founded", k, d["uid"], -1, .3, .22, f"{d['name']} founded", f"Thirty-five people left {s['name']}.", site=d["uid"])
            if s["pop"] < 22 or (causes_next.get(s["uid"]) is not None and rng.random() < .12 and len(alive) > 8):
                s["ended"] = f
                for p in list(s["cast"]):
                    die(p, f)
                for q in alive:
                    q["links"] = [x for x in q["links"] if x[0] is not s]
                cs = causes_next.get(s["uid"])
                event(f, "site_abandoned", c, s["uid"], -1, .5, .45, f"{s['name']} was abandoned",
                      "The last families walked out before the cold." if cs is None else "Too little was left standing to stay.", [cs] if cs is not None else [], site=s["uid"])
                continue
            if s["fed"] < .5 and rng.random() < .008:
                event(f, "famine", c, s["uid"], -1, .6, .5, f"Hunger at {s['name']}", "A long winter outlasted the stores.", site=s["uid"])
            total += s["pop"]
        alive = [s for s in alive if s["ended"] is None]
        # a split: some daughters follow their own root
        if f % 45 == 44 and alive:
            s = max(alive, key=lambda q: q["pop"] * (q["root"] is not q) * rng.random())
            if s["root"] is not s:
                old = s["root"]
                kin = [q for q in alive if q["root"] is old and xyz[q["cell"]] @ xyz[s["cell"]] > np.cos(.3)]
                shift = (s["folk"] + rng.uniform(-.045, .045)) % 1
                for q in kin:
                    q["root"], q["folk"] = s, float(shift)
                event(f, "split", s["cell"], s["head"]["uid"], old["head"]["uid"], .7, .85, f"{s['name']} breaks with {old['name']}",
                      f"{s['head']['name']} took {len(kin)} settlements out of {old['head']['name']}'s following.", uid=s["head"]["uid"], site=s["uid"])
        for s in alive:
            if s["root"]["ended"] is not None:
                s["root"] = s
        if total > best_pop * 1.5 and f > 10:
            best_pop = total
            s = max(alive, key=lambda q: q["pop"])
            event(f, "pop_record", s["cell"], s["uid"], -1, .3, .3, f"{int(total):,} people", f"More than ever before. {s['name']} is the largest place.", site=s["uid"])

        # --- fields
        dens = np.zeros(C)
        fw = np.zeros(C)
        fx = np.zeros((C, 2))
        power, goods = np.zeros(C), np.zeros(C)
        for s in alive:
            dens[s["cell"]] += s["pop"]
            power[s["cell"]] += s["power"]
            for q, tr, path in s["links"]:
                goods[path] += tr
                road[path] = np.minimum(1, road[path] + .004 * min(tr, 6))
        for s in alive:
            w = s["pop"]
            fw[s["cell"]] += w
            fx[s["cell"]] += w * np.array([np.cos(2 * np.pi * s["folk"]), np.sin(2 * np.pi * s["folk"])])
        soak = dens.copy()
        for _ in range(int(4 * ncell)):
            soak = np.maximum(soak, 0) * .52 + .48 * soak[nbr].mean(1)
            fx = fx * .52 + .48 * fx[nbr].mean(1)
        soak += np.minimum(goods, 40) * .5                       # people on the roads
        hue = (np.arctan2(fx[:, 1], fx[:, 0]) / (2 * np.pi)) % 1
        people_folk = np.where(np.hypot(*fx.T) > 1e-3, hue, people_folk)
        density = soak * land / area
        farm = np.clip(farm * .9 + .1 * np.clip(soak / 45, 0, 1) * (warmth > -4) * (h < 1200), 0, 1) * land
        forest = np.clip(forest + .004 * forest * (1 - forest) * 4 * (moist0 > .35) - .02 * farm * forest, 0, 1)
        dirt = np.clip(spread(dirt, nbr, 1, .06) * .996, 0, 1)
        road *= .998
        val = dict(temp=temp, snow=snow, ice=ice, moist=moist, forest=forest, farm=farm, dirt=dirt, ash=ash, road=road,
                   people=density, folk=people_folk, power=power, flowgoods=goods)
        q = np.empty((len(FIELDS), C), np.uint8)
        for k, (name, lo, hi, log) in enumerate(FIELDS):
            v = val[name]
            if log:
                b = np.where(v < lo * .5, 0, np.clip(np.round(255 * np.log(np.maximum(v, 1e-9) / lo) / np.log(hi / lo)), 1, 255))
            else:
                b = np.clip(np.round(255 * (v - lo) / (hi - lo)), 0, 255)
            q[k] = b.astype(np.uint8)
        first = f % PER_CHUNK == 0
        block += (q if first else q - prev).tobytes()
        prev = q

        # --- tables
        rows = np.zeros((len(alive), len(SITE_FIELDS)), "<f4")
        for r, s in enumerate(alive):
            ms = sorted(s["machines"], key=lambda m: -m[1])[:6]
            mm = [x for i in range(6) for x in ((ms[i][0], int(ms[i][1])) if i < len(ms) else (-1, 0))]
            ll = [x for i in range(6) for x in ((s["links"][i][0]["uid"], s["links"][i][1] * (.6 + .4 * np.sin(f * .3 + i)) ) if i < len(s["links"]) else (-1, 0))]
            rows[r] = [s["uid"], s["cell"], int(s["pop"]), s["folk"], s["root"]["head"]["uid"], s["head"]["uid"], s["fed"], s["warm"], s["power"], *mm, *ll]
        folks = [s["head"] for s in sorted(alive, key=lambda s: -s["pop"])]
        rest = sorted((p for s in alive for p in s["cast"] if p is not s["head"]), key=lambda p: -p["fame"])
        folks = (folks + rest)[:256]
        prow = np.zeros((len(folks), len(PERSON_FIELDS)), "<f4")
        for r, p in enumerate(folks):
            s = p["site"]
            head = p is s["head"]
            boss = -1 if head and s["root"] is s else (s["root"]["head"]["uid"] if head else s["head"]["uid"])
            rank = int(s["pop"]) + (sum(int(q["pop"]) for q in alive if q["root"] is s) if s["root"] is s else 0) if head else 0
            prow[r] = [p["uid"], s["cell"], s["uid"], p["job"], p["health"] * s["fed"] ** .3, boss, rank, p["folk"] if not head else s["folk"], (step - p["born"]) / 52, p["fame"]]
        block += np.uint16(len(rows)).tobytes() + rows.tobytes() + np.uint16(len(prow)).tobytes() + prow.tobytes()

        summary["pop"].append(int(total))
        summary["sites"].append(len(alive))
        summary["machines"].append(int(sum(int(m[1]) for s in alive for m in s["machines"])))
        if f % 7 == 0 or f in (15, 16, 17, frames - 1):
            hashes[f] = dict(fields=hashlib.sha256(q.tobytes()).hexdigest(), sites=hashlib.sha256(rows.tobytes()).hexdigest(),
                             people=hashlib.sha256(prow.tobytes()).hexdigest(), n=[len(rows), len(prow)])
            for _ in range(4):
                k, c = int(rng.integers(len(FIELDS))), int(rng.integers(C))
                name, lo, hi, log = FIELDS[k]
                b = int(q[k, c])
                samples.append([f, name, c, b, float(lo * (hi / lo) ** (b / 255) if log and b else 0 if log else lo + (hi - lo) * b / 255)])
        if f % PER_CHUNK == PER_CHUNK - 1 or f == frames - 1:
            path = f"chunk_{len(chunks):05d}.bin"
            (out / path).write_bytes(gzip.compress(block, 6, mtime=0))
            chunks.append(path)
            block = b""

    # ---- side files
    prof = []
    for i, (build, effect, k, drive, name, text) in enumerate(DESIGNS):
        if i not in invented:
            continue
        f, s, who = invented[i]
        a = build().a
        eff, tmp, fuel = np.zeros((8, 8)), np.zeros(8), np.zeros(8)
        for p in range(8):
            r = works(drive, p)
            eff[p, E[effect]] = round(k * r, 2)
            tmp[p] = {"smelt": 780 + 90 * k}.get(effect, 15) * bool(r) + N.PROBES[p][2] * (not r)
            fuel[p] = 0 if drive != "fire" else round(60 + 25 * k, 1)
        par = [j for j in invented if j < i and DESIGNS[j][1] == effect][-1:]
        prof.append(dict(id=i, name=name, text=text, step=f * SPF, site_uid=s["uid"], maker_uid=who["uid"], parent=par,
                         part=a["part"].ravel().tolist(), orient=a["orient"].ravel().astype(int).tolist(), mat=a["mat"].ravel().astype(int).tolist(),
                         omega=a["omega"].ravel().round(3).tolist(), effect=eff.tolist(), temp=tmp.tolist(), fuel=fuel.tolist(),
                         crew=2 if drive == "crew" else 1, life=int(150 + 60 * i), burst=.002 * (drive == "fire") * (1 + i / 6), power=[round(k * 900 * works(drive, p)) for p in range(8)]))
    events.sort(key=lambda e: (e["step"], e["id"]))
    order = {e["id"]: i for i, e in enumerate(events)}
    for i, e in enumerate(events):
        e["id"], e["causes"] = i, [order[c] for c in e["causes"]]
    big = sorted(events, key=lambda e: -e["score"])
    why = {}
    for e in [e for e in big if e["kind"] in (N.EV["split"], N.EV["invention"], N.EV["site_abandoned"])][:12]:
        same = int(rng.integers(0, 9))
        nm = cast[e["uid"]]["name"] if e["uid"] in cast else None
        why[e["id"]] = dict(text=f"Example text, not a measurement. Without {nm or 'this'}, it happened in {same} of 16 reruns.",
                            chain=[*e["causes"], e["id"]], trials=16, same=same, without_uid=e["uid"])
    minerals = ["Grey plastic clay that hardens in fire", "A white crumbling stone that helps ore melt", "A soft red metal that melts easily", "A hard dark ore, stubborn in the fire",
                "Black rock that burns long and hot", "Coarse tough stone, good for grinding", "Clear brittle sand", "A heavy pale metal, slightly poisonous",
                "Yellow salt that eats at skin", "Light porous stone", "A bright soft metal nobody can use yet", "Tarry liquid that burns with smoke"]
    raw = [("Wood", 0), ("Fibre", 0), ("Grain", 0), ("Meat and hide", 0), *[(m, 0) for m in minerals]]
    made = [("A hard golden metal that casts well", 120, [6, 11, 0]), ("Brittle iron, strong when pressed", 200, [7, 8, 0]),
            ("Fired brick that shrugs off heat", 90, [4, -1, 0]), ("Rope", 30, [1, -1, 4])]
    prng = np.random.default_rng(3)
    props = lambda: [round(float(x), 3) for x in prng.uniform([600, 1, 0, 0, 200, 200, 0, 0, 0, 0, 0, 0], [8000, 200, 1, 8, 1700, 900, 30, 1, 1, .4, .1, 1])]
    mats = [dict(slot=i, alive_from_frame=a, text=t, props=props(), src=[-1, -1, -1]) for i, (t, a) in enumerate(raw)]
    mats += [dict(slot=16 + i, alive_from_frame=a, text=t, props=props(), src=s) for i, (t, a, s) in enumerate(made)]
    dump = lambda name, x: (out / name).write_text(json.dumps(x, separators=(",", ":")))
    dump("events.json", events)
    dump("designs.json", prof)
    dump("cast.json", {str(u): dict(name=p["name"], born_step=p["born"], died_step=p["died"], mum=p["mum"], temper=p["temper"],
                                    text=f"Born to the {names_of_folk[folk_id.get(p['folk'], 0)]}. Lives at {p['site']['name']}.") for u, p in cast.items()})
    dump("sites.json", {str(s["uid"]): dict(name=s["name"], cell=s["cell"], founded_step=s["founded"] * SPF, ended_step=None if s["ended"] is None else s["ended"] * SPF) for s in sites})
    dump("why.json", why)
    dump("manifest.json", dict(
        version=1, title="Practice planet (made up, not simulated)", seed=seed,
        causes=dict(seed=seed, tilt=TILT, ecc=.06, year_scale=YEAR_SCALE, sun=.96, uv=.2, day_hours=31, gravity=7.4, air=1.5, water=.56, tectonics=.7, metal=.6),
        planet_text="A cool, tilted world with winters five years long. Quakes along the ridges, good ore under them.",
        n_face=n_face, radius_km=300, step0=0, steps_per_frame=SPF, n_frames=frames, frames_per_chunk=PER_CHUNK, chunks=chunks, land=land_files,
        fields=[dict(name=n, lo=lo, hi=hi, log=lg) for n, lo, hi, lg in FIELDS], site_fields=SITE_FIELDS, person_fields=PERSON_FIELDS,
        names=dict(jobs=N.JOBS, plan=N.PLAN, events=N.EVENTS, parts=N.PARTS, orients=N.ORIENTS, effects=N.EFFECTS, temper=N.TEMPERS, props=N.PROPS),
        mats=mats, summary=summary, events="events.json", designs="designs.json", cast="cast.json", why="why.json"))
    pts = rng.normal(size=(200, 3))
    from kindling.core.grid import locate
    dump("check.json", dict(hashes=hashes, samples=samples, points=pts.tolist(), locate=locate(pts, n_face).tolist(),
                            xyz=[[int(c), *map(float, xyz[c])] for c in rng.integers(0, C, 50)], nbr=[[int(c), *map(int, nbr[c])] for c in rng.integers(0, C, 200)],
                            land=[int(np.round(h[c])) for c in range(0, C, 97)]))
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(f"{out}: {frames} frames, {len(events)} events, {len(sites)} sites ({len(alive)} alive), {len(cast)} cast, {int(total):,} people, {size:.1f} MB")


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(root / "runs" / "fake"))
    ap.add_argument("--n-face", type=int, default=48)
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate(a.out, a.n_face, a.frames, a.seed)
