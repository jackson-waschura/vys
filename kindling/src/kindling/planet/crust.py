"""Ground from causes: drifting plates, the belts and trenches between them, hotspots, scars, then rain and rivers.

Distances on the sphere are in radians; 1 radian is 300 km, 0.1 is 30 km. Heights are metres for a 9.8 m/s2
world until `R = 9.8 / gravity` scales them: rock piles higher where it weighs less.
"""
import jax
import jax.numpy as jnp
from ..core.config import RADIUS_KM
from ..core.struct import struct
from . import rivers
from .noise import fbm, fields, ridged, smooth

PLATES = 20
OLD_PLATES = 9
HOTSPOTS, CHAIN = 6, 9
CRATERS = 28
SEA_KM2 = 9000.0     # smaller hollows below sea level are lakebeds, not sea


@struct
class Plates:
    centre: jnp.ndarray   # [K,3]
    weight: jnp.ndarray   # [K] bigger = larger plate; -9 = not used
    spin: jnp.ndarray     # [K,3] rotation vector, about 1 in size
    buoy: jnp.ndarray     # [K] 0..1; the heavier side dives under
    warp: jnp.ndarray     # scalar, how ragged the edges are


@struct
class Geology:            # everything ore, soil and stress want to know about how a cell came to be
    height: jnp.ndarray
    plate: jnp.ndarray
    down: jnp.ndarray
    area_up: jnp.ndarray  # km2 drained through the cell
    cont: jnp.ndarray     # 0 ocean crust .. 1 continent
    squeeze: jnp.ndarray  # 0..1 plates pushing together here
    part: jnp.ndarray     # 0..1 plates pulling apart here
    grind: jnp.ndarray    # 0..1 any motion across a boundary here
    arc: jnp.ndarray      # 0..1 volcanoes above a sinking plate
    root: jnp.ndarray     # 0..1 folded mountain belts, new
    old_root: jnp.ndarray # 0..1 worn-down belts of an earlier world
    hot: jnp.ndarray      # 0..1 hotspot lava
    crater: jnp.ndarray   # 0..1 impact scar
    core: jnp.ndarray     # 0..1 ancient quiet continental heart
    gravel: jnp.ndarray   # 0..1 river-laid ground
    basin: jnp.ndarray    # 0..1 hollows that filled with mud or salt
    wet: jnp.ndarray      # 0..1 rough long-term rainfall
    slope: jnp.ndarray    # m per km, steepest


def _unit(v):
    return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _spread_points(key, n, tries=12):
    """Random points on the sphere that keep their distance from one another."""
    cand = _unit(jax.random.normal(key, (n, tries, 3)))

    def body(i, pts):
        near = jnp.where(jnp.arange(n) < i, jnp.einsum("tk,mk->tm", cand[i], pts), -2.0).max(-1)
        return pts.at[i].set(cand[i, jnp.argmin(near)])
    return jax.lax.fori_loop(1, n, body, jnp.zeros((n, 3)).at[0].set(cand[0, 0]))


def plate_spin(seed, k):
    """[k,3] how each plate turns, from the planet's seed and the plate's id. `nature.hazard.faults` works out the same
    numbers for its quakes and vents, so today's shaking follows from the motion that raised the mountains. A test
    fails if the two drift apart."""
    def scramble(x, salt):
        x = x.astype(jnp.uint32) * jnp.uint32(2654435761) + salt.astype(jnp.uint32) * jnp.uint32(40503)
        x = (x ^ (x >> 15)) * jnp.uint32(2246822519)
        x = (x ^ (x >> 13)) * jnp.uint32(3266489917)
        return ((x ^ (x >> 16)) >> 8).astype(jnp.float32) / 16777216.0
    seed = jnp.asarray(seed, jnp.int32)
    return jnp.stack([scramble(jnp.arange(k), seed * 3 + 11 + i) * 2 - 1 for i in range(3)], -1)


def make_plates(key, tect, k_max, k_lo, k_hi, spin=None) -> Plates:
    """`spin` None draws the plates' motion here; otherwise it is given."""
    k = jax.random.split(key, 6)
    count = k_lo + (k_hi - k_lo) * jnp.clip(0.55 * tect + 0.45 * jax.random.uniform(k[0]), 0, 1)
    used = jnp.arange(k_max) < jnp.round(count)
    size = jnp.clip(0.13 * jax.random.normal(k[1], (k_max,)), -0.22, 0.30)
    spin = jax.random.normal(k[2], (k_max, 3)) * 0.62 if spin is None else spin
    return Plates(_spread_points(k[3], k_max), jnp.where(used, size, -9.0), spin,
                  jax.random.uniform(k[4], (k_max,)), 0.10 + 0.08 * jax.random.uniform(k[5]))


def _score(pl, q):
    return q @ pl.centre.T + pl.weight


def contacts(pl: Plates, p, q):
    """For each point: its plate, distance to its border with every other plate, and closing speed there
    (positive = pushing together, about -1..1). Continuous along each border."""
    s = _score(pl, q)
    a = jnp.argmax(s, -1)
    gap = jnp.linalg.norm(pl.centre[:, None] - pl.centre[None], axis=-1)[a]           # [C,K]
    x = (s.max(-1, keepdims=True) - s) / jnp.maximum(gap, 0.2)
    x = jnp.where((jnp.arange(s.shape[-1]) == a[:, None]) | (pl.weight < -5), 9.0, x)
    # closing speed = (v_a - v_k) . (c_k - c_a)/|..|, with v = spin x p; written with triple products to stay small
    rel = pl.spin[a][:, None] - pl.spin[None]                                          # [C,K,3]
    n = (pl.centre[None] - pl.centre[a][:, None]) / jnp.maximum(gap, 0.2)[..., None]
    v = jnp.cross(rel, p[:, None])
    close = jnp.sum(v * n, -1)
    speed = jnp.linalg.norm(v, axis=-1)
    return a, x, jnp.tanh(close * 1.3), jnp.tanh(speed)


def _bell(x, w):
    return jnp.exp(-jnp.square(x / w))


def _most(terms):
    """Soft maximum over plate borders so that a cell near a triple point is not lifted twice."""
    return jnp.max(terms, -1)


WHOLE = 2.0 ** 30


def _ranked(x, area):
    """(order from lowest to highest, share of the surface up to and including each, in units of 1/WHOLE). Whole numbers,
    because a million small areas added up in float32 drift by several percent."""
    o = jnp.argsort(x, stable=True)
    return o, jnp.cumsum(jnp.round(area / area.sum() * WHOLE).astype(jnp.int32)[o])


def _in_pieces(f, n, *cols):
    """f over the cells a piece at a time. Every plate, vent and crater is compared with every cell in there, and on the
    finest grid holding all of that at once would take gigabytes."""
    k = 1
    while n % (2 * k) == 0 and n // (2 * k) >= 64:
        k *= 2
    cut = lambda x: x.reshape(6 * k, n * n // k, *x.shape[1:])
    return jax.tree.map(lambda x: x.reshape(6 * n * n, *x.shape[2:]),
                        jax.lax.map(lambda c: f(*c), jax.tree.map(cut, cols)))


def sea_level(h, area, water):
    """Height with the given share of the surface below it."""
    o, cum = _ranked(h, area)
    k = jnp.clip(jnp.searchsorted(cum, jnp.asarray(water * WHOLE, jnp.int32)), 1, h.shape[0] - 1)
    return 0.5 * (h[o[k - 1]] + h[o[k]])


def settle_sea(h, g, water, tilt, keep, down, rounds=3):
    """Move heights so the wanted share lies under one real sea. Puddles below sea level are filled to their rim
    and become lowland, so the sea can end a hair short of the target. `keep` cells stay the floor of a basin
    with no outlet. Every land cell ends above the cell it drains to. -> (height, down)"""
    area = jnp.asarray(g.area)

    def once(_, s):
        h, down = s
        h = h - sea_level(h, area, water)
        size = rivers.patch_area(h < 0, g)
        sea = (h < 0) & (size > jnp.minimum(SEA_KM2, 0.999 * size.max()))
        low = jnp.where(sea, h, jnp.maximum(h, 0.5))
        base = sea | (keep & (low <= low[g.nbr].min(-1)))       # a floor that has found a way down is no basin
        h = jnp.where(sea, h, rivers.fill(low, base, g, tilt, down))
        return h, rivers.steepest(h, base, g)
    return jax.lax.fori_loop(0, rounds, once, (h, down))


def _hypsometry(u):
    """Height against rank, u = 0 at the shore: plain and tableland above, shelf then steep fall to the abyss below."""
    land = 50 * smooth(u, 0, .02) + 720 * jnp.clip(u, 0, 1) ** 0.9
    shelf = -170 * smooth(-u, 0.0, 0.07)
    deep = -3300 * smooth(-u, 0.06, 0.19) - 900 * smooth(-u, 0.15, 0.6)
    return land + shelf + deep


def winds(p):
    """Unit east vector and rough prevailing wind sign (+1 blows to the east) by latitude."""
    east = _unit(jnp.stack([-p[:, 1], p[:, 0], jnp.zeros_like(p[:, 0])], -1) + 1e-6)
    lat = jnp.abs(jnp.arcsin(jnp.clip(p[:, 2], -1, 1))) * 180 / jnp.pi
    sign = -1 + 2 * smooth(lat, 24, 36) - 2 * smooth(lat, 58, 70)
    return east, sign, lat


def rough_rain(h, g, R, sweeps):
    """0..1 long-run wetness: sea air carried by prevailing winds, wrung out by high ground. Used to decide what
    erodes, where salt basins form and which soils are leached; the weather itself belongs to `nature`."""
    p = jnp.asarray(g.xyz)
    east, sign, lat = winds(p)
    toward = p[g.nbr] - p[:, None]
    up = jnp.maximum(0.0, -jnp.einsum("cdk,ck->cd", toward, east) * sign[:, None]) + 0.15 * jnp.asarray(g.dist) / RADIUS_KM
    up = up / up.sum(-1, keepdims=True)
    sea = h < 0
    climb = jnp.maximum(0.0, jnp.maximum(h, 0) - (up * jnp.maximum(h, 0)[g.nbr]).sum(-1)) / R
    keep = jnp.exp(-g.dist.mean(-1) / 600.0 - climb / 1800.0)
    keep0 = jnp.exp(-g.dist.mean(-1) / 600.0)      # what falls inland is partly breathed out again by the ground
    m = sea.astype(jnp.float32)
    m = jax.lax.fori_loop(0, sweeps, lambda _, m: jnp.where(sea, 1.0, keep * (up * m[g.nbr]).sum(-1) + 0.22 * (1 - keep0)), m)
    belt = 0.35 + 0.65 * _bell(lat, 16) + 0.5 * _bell(lat - 50, 18) - 0.12 * _bell(lat - 27, 9)
    lift = 1 + jnp.minimum(climb / 500.0, 0.8)
    return jnp.clip(m * belt * lift, 0, 1)


def _raise(causes, pl, old, p, f, u, K, vigour, finest):
    """Everything that builds or breaks ground before the first rain, for the cells at p. u is a cell's rank by height
    above the shore, f the noise fields of `shape`. -> (height, how it came about)"""
    tect = causes.tectonics
    warp, warp_old = f[:, :3], f[:, 3:6]
    n_along, n_fold, n_swell, n_rough, n_sea, n_cone, n_rim, _ = f[:, 6:].T
    a, x, close, speed = contacts(pl, p, p + pl.warp * warp)
    _, xo, closeo, _ = contacts(old, p, p + 0.14 * warp_old)
    cont = smooth(u, -0.17, -0.05)
    h = _hypsometry(u)

    # --- borders ---
    push, pull = jnp.maximum(close, 0), jnp.maximum(-close, 0)
    db = pl.buoy[a][:, None] - pl.buoy[None]
    over = jax.nn.sigmoid(db * 9.0)                      # 1 = this side rides over, 0 = this side dives
    crest = ridged(p + .02 * warp, K(7), 6.0, 6, .68, finest)
    along = jnp.clip(0.75 + 0.35 * n_along, 0.15, 1.4)   # belts rise and sink along their length
    c = cont[:, None]
    w_belt = 0.055 + 0.075 * over * (0.6 + 0.8 * tect)
    belt = push * jnp.exp(-jnp.power(x / w_belt, 1.6))
    fold = 0.5 + 0.5 * jnp.cos(x * 62.0 + 1.6 * n_fold[:, None])
    root = _most(belt * c)
    folds = _most(belt * c * (0.72 + 0.28 * fold))
    isle = _most(push * (1 - c) * over * _bell(x - 0.075, 0.030))
    trench = _most(push * (1 - c) * (1 - over) * _bell(x, 0.040)) + _most(push * (1 - c) * over * _bell(x, 0.018))
    arc = _most(push * over * _bell(x - 0.085, 0.045))
    rift = _most(pull * c * _bell(x, 0.036))
    shoulder = _most(pull * c * _bell(x - 0.085, 0.040))
    ridge = _most(pull * (1 - c) * jnp.exp(-x / 0.16))
    cleft = _most(pull * (1 - c) * _bell(x, 0.018))

    peaks = 0.42 + 0.85 * crest
    h = h + vigour * along * peaks * (5600 * folds)
    h = h + vigour * (2600 * isle + 3400 * isle * crest * jnp.clip(along, .3, 1.3))
    h = h - vigour * 2600 * trench + 1500 * ridge * (1 - trench) - 500 * cleft
    h = h - (450 + 950 * tect) * rift + (250 + 750 * tect) * shoulder * (0.6 + 0.6 * crest)

    old_root = _most(jnp.maximum(closeo, 0) * jnp.exp(-jnp.power(xo / 0.075, 1.7))) * cont
    h = h + 1150 * old_root * (0.35 + ridged(p, K(10), 6.0, 5, .55, finest))
    # Broad swells and tablelands inside continents, then roughness that grows with the relief.
    h = h + cont * 520 * jnp.maximum(0, n_swell) ** 1.5 + cont * smooth(u, .0, .08) * 95 * n_rough
    h = h + 130 * n_sea * (1 - cont)

    # --- hotspots: the plate slides over a fixed plume and carries the dead volcanoes away ---
    kh = jax.random.split(K(14), 4)
    spot = _unit(jax.random.normal(kh[0], (HOTSPOTS, 3)))
    alive = jax.random.uniform(kh[1], (HOTSPOTS,)) < 0.15 + 0.75 * tect
    under = jnp.argmax(_score(pl, spot), -1)
    drift = jnp.cross(pl.spin[under], spot)
    drift = drift / jnp.maximum(jnp.linalg.norm(drift, axis=-1, keepdims=True), .25)
    t = jnp.arange(CHAIN) * 0.075
    puff = jax.random.uniform(kh[2], (HOTSPOTS, CHAIN))
    vents = _unit(spot[:, None] + drift[:, None] * t[None, :, None]
                  + 0.018 * jax.random.normal(kh[3], (HOTSPOTS, CHAIN, 3)))
    big = alive[:, None] * jnp.exp(-t / 0.33) * (0.45 + 0.75 * puff)
    d = jnp.arccos(jnp.clip(jnp.einsum("ck,hvk->chv", p, vents), -1, 1)) * (1 + 0.15 * n_cone)[:, None, None]
    cone = (big * jnp.exp(-d / 0.040)).max((1, 2))
    apron = (big * _bell(d, 0.10)).max((1, 2))
    h = h + cone * jnp.where(cont > .5, 3000, 5600) * (0.6 + 0.5 * tect) + apron * jnp.where(cont > .5, 250, 1300)
    hot = jnp.clip(apron * 1.1, 0, 1)

    # --- impact scars last on worlds with little air to burn meteors up and little motion to heal the crust ---
    kc = jax.random.split(K(16), 3)
    many = 1.5 + 26 * jnp.clip(1.15 - 1.5 * tect, 0, 1) * jnp.exp(-1.1 * causes.air)
    hit = jnp.arange(CRATERS) < many
    cr = 0.022 + 0.16 * jax.random.uniform(kc[0], (CRATERS,)) ** 4
    z = jnp.arccos(jnp.clip(p @ _unit(jax.random.normal(kc[1], (CRATERS, 3))).T, -1, 1)) / cr
    z = z * (1 + 0.07 * n_rim)[:, None]
    depth = hit * (250 + 7000 * cr) * (0.4 + 0.6 * jax.random.uniform(kc[2], (CRATERS,)))
    bowl = jnp.where(z < 1, -1 + 1.25 * z ** 2.5, 0.42 * jnp.exp(-(z - 1) * 3.6)) + 0.35 * jnp.exp(-(z / 0.17) ** 2) * (cr > .05)
    h = h + (depth * bowl).sum(-1)
    crater = (hit * smooth(1.35 - z, 0, .3)).max(-1)

    fire = 0.25 + 0.75 * smooth(tect, 0.03, 0.4)          # a dying crust melts little rock
    return h, (a.astype(jnp.int32), cont, x.min(-1), xo.min(-1), _most(push * _bell(x, .07)), fire * _most(pull * _bell(x, .06)),
               _most(speed * _bell(x, 0.055)), arc * fire, root, old_root, hot, crater)


def shape(causes, cfg, g, key) -> Geology:
    p, area = jnp.asarray(g.xyz), jnp.asarray(g.area)
    K = lambda n: jax.random.fold_in(key, n)
    finest = 1.5 * 1.5708 / cfg.n_face
    specs = [(30 + a, 1.7, 6, .55) for a in range(3)] + [(33 + a, 1.7, 6, .55) for a in range(3)] + [
        (8, 2.6, 3, .5), (9, 3.0, 3, .5), (11, 1.9, 3, .5), (12, 7.0, 6, .68), (13, 5.0, 5, .6), (15, 6.0, 3, .5),
        (17, 7.0, 3, .5), (20, 4.0, 4, .5)]
    tect, R = causes.tectonics, 9.8 / causes.gravity
    vigour = 0.35 + 0.85 * tect          # how tall the belts stand

    # --- plates now, and an older arrangement whose mountains are nearly gone ---
    pl = make_plates(K(1), tect, PLATES, 6, PLATES, plate_spin(causes.seed, PLATES))
    old = make_plates(K(3), jnp.float32(.5), OLD_PLATES, 5, OLD_PLATES)

    # --- where continents are: rank a smooth field so that the wanted share of ground stands above the sea ---
    lumps = jnp.where(jax.random.uniform(K(5)) < .4, 0.9, 1.25)

    def lay_out(p):
        f = jnp.stack(fields(p, key, specs, finest), -1)
        mix = jax.nn.softmax(_score(pl, p + pl.warp * f[:, :3]) * 14.0, -1)      # plates carry continents, but coasts need
        return f, 3.0 * (mix @ (pl.buoy - 0.5)) + 0.75 * fbm(p * lumps, K(6), 1.0, 7, 0.56, finest)     # not follow borders
    f, raw = _in_pieces(lay_out, cfg.n_face, p)
    o, upto = _ranked(raw, area)
    u = jnp.zeros_like(raw).at[o].set(upto / WHOLE) - causes.water
    h, geo = _in_pieces(lambda p, f, u: _raise(causes, pl, old, p, f, u, K, vigour, finest), cfg.n_face, p, f, u)
    a, cont, x, xo, squeeze, part, grind, arc, root, old_root, hot, crater = geo
    n_soft = f[:, -1]

    # --- rain and rivers ---
    h = h * R
    core = cont * smooth(x, 0.10, 0.28) * smooth(xo, 0.03, 0.12) * (1 - hot) * smooth(u, .03, .12)
    h, down, area_up, basin, gravel, wet = _erode(h, causes, g, R, n_soft)

    slope = (jnp.abs(jnp.maximum(h, 0)[:, None] - jnp.maximum(h, 0)[g.nbr]) / g.dist).max(-1)
    return Geology(h, a, down, area_up, cont, squeeze, part, grind, arc, root, old_root, hot,
                   crater, core, gravel, basin, wet, slope)


ROUNDS = 7


def _erode(h, causes, g, R, n_soft):
    area, n = jnp.asarray(g.area), h.shape[0]
    cell_km = float(4 * 3.14159 * RADIUS_KM ** 2 / n) ** .5
    sweeps = int(700 / cell_km)
    self = jnp.arange(n, dtype=jnp.int32)
    tilt = rivers._tilt(n) * R
    raw = h - sea_level(h, area, causes.water)
    rim, down = settle_sea(raw, g, causes.water, tilt, jnp.zeros(n, bool), self)
    # Inland ground below the sea keeps its hollows but is squeezed to just above zero.
    h = jnp.where(rim < 0, rim, jnp.where(raw > 20, raw, 20 * jnp.exp((raw - 20) / (300 * R))))
    wet = rough_rain(h, g, R, sweeps)
    # Deep hollows under dry skies never overflow: salt lakes with no way out.
    deep = jnp.where(rim < 0, 0.0, rim - raw)
    hollow = rivers.components(deep > 15 * R, g)
    ids = jnp.where(hollow >= 0, hollow, n)
    floor = jax.ops.segment_min(h, ids, num_segments=n + 1)[ids]
    size = rivers.patch_area(deep > 15 * R, g)
    most = jax.ops.segment_max(deep, ids, num_segments=n + 1)[ids]
    pit = (hollow >= 0) & (h <= floor) & (size > 1500) & (most > 200 * R) & (wet < 0.17)
    basin = smooth(deep, 20 * R, 200 * R)
    soft = jnp.exp(0.55 * n_soft)                      # soft beds cut deep, hard ones stand out as ledges
    age = 0.018 * jnp.clip(causes.air / 1.2, .25, 1.8) ** 0.6     # thin air means little rain ever fell

    def once(i, s):
        h, basin, gravel, down = s
        base = (h < 0) | pit | (self == jnp.argmin(h))
        w = rivers.fill(h, base, g, tilt, down)
        down = rivers.steepest(w, base, g)
        d = jnp.maximum(rivers.down_dist(down, g), 1.0)
        runoff = rivers.accumulate(down, area * (0.12 + wet))
        F = age * soft * runoff ** 0.52 / d * 6.0
        flat = smooth(runoff, 400, 4000) * jnp.exp(-(w - w[down]) / d / (6 * R)) * (h >= 0)
        # Mud settles in hollows; the outlet is cut down as the hollow fills.
        h1 = jnp.where(base, h, h + 0.5 * (w - h))
        low = jnp.where(base, h1, (h1 + F * jnp.maximum(h1[down], 0)) / (1 + F))
        for _ in range(3):
            low = jnp.where(base, h1, (h1 + F * jnp.maximum(low[down], 0)) / (1 + F))
        # Slopes creep: steep ground slumps toward the mean of its neighbours, more so on fine grids.
        mean = low[g.nbr].mean(-1)
        steep = jnp.abs(low - mean) / cell_km / R
        creep = 0.01 + 0.16 * smooth(steep, 110, 380)
        low = jnp.where(base, low, jnp.maximum(low + creep * (mean - low), jnp.minimum(low, 2.0)))
        # Rivers build land where they meet a shallow sea.
        into = rivers.segsum(jnp.where((h >= 0) & (down != self), runoff, 0.0), down, n)
        delta = (h < 0) & (h > -160 * R) & (into > 9000 * (0.5 + soft))
        low = jnp.where(delta, 3.0, low)
        return low, jnp.maximum(basin, smooth(w - h, 20 * R, 160 * R)), jnp.maximum(gravel * .9, jnp.maximum(flat, delta)), down

    h, basin, gravel, down = jax.lax.fori_loop(0, ROUNDS, once, (h, basin, jnp.zeros(n), down))
    dry, down = settle_sea(h, g, causes.water, tilt, pit, down)
    basin = jnp.maximum(basin, smooth(dry - h, 5 * R, 60 * R)) * (dry >= 0)
    # Peaks can only stand as high, and trenches gape as deep, as the rock's own weight allows. The lightest worlds stop
    # short of that because a recording holds heights up to 32 km.
    most = jnp.minimum(11000 * R, 31000.0)
    h = most * jnp.tanh(dry / most)
    down = rivers.steepest(h, down == self, g)
    return h, down, rivers.accumulate(down, area), basin, gravel * (h >= 0), rough_rain(h, g, R, sweeps)
