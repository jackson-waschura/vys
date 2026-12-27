"""The atmosphere: heat, wind and vapour, solved on a coarse cube-sphere no finer than 32 cells per face edge.

Weekly-mean weather varies over hundreds of cells of the land grid, so solving it coarsely costs little accuracy and
keeps the step cheap at every tier. All horizontal distances here are ANGLES (radians): the planet is only 300 km
across, but its air is meant to behave like that of a world-sized planet, so winds are converted with Earth's radius.
"""
import functools
import jax
import jax.numpy as jnp
import numpy as np
from ..core.grid import make_grid
from ..core.config import RADIUS_KM
from ..core.struct import struct

WEEK_S = 604800.0
MS_TO_RAD_WEEK = WEEK_S / 6.371e6
LEAN = 1.55
N_WAVES = 28
N_BANDS = 24
N_STORMS = 6


def air_n(n):
    """Largest divisor of n that is <= 32."""
    return max(d for d in range(1, min(n, 32) + 1) if n % d == 0)


@struct
class Aloft:                    # static geometry, numpy
    xyz: np.ndarray             # [A,3]
    lat: np.ndarray             # [A]
    east: np.ndarray            # [A,3]
    north: np.ndarray           # [A,3]
    nbr: np.ndarray             # [A,4]
    chord: np.ndarray           # [4,3,A] unit direction to each neighbour
    out: np.ndarray             # [4,A] edge / area, 1/rad: flux leaving c over side k per unit speed
    lap: np.ndarray             # [4,A] diffusion weights, 1/rad2
    lap_all: np.ndarray         # [A] the four of them together
    grad: np.ndarray            # [4,3,A] gradient (per rad) from the 4 neighbour differences
    area: np.ndarray            # [A] share of the sphere
    slow: np.ndarray            # [A,K] broad wave patterns (interannual)
    fast: np.ndarray            # [A,K] weather-sized wave patterns
    band: np.ndarray            # [2,A] int: the two latitude bands around a cell
    band_w: np.ndarray          # [2,A] and their weights
    band_mean: np.ndarray       # [B,A] zonal averaging
    share: np.ndarray           # [C] fine cell area / its coarse cell area


@functools.lru_cache(maxsize=8)
def stencil(n, m):
    """Bilinear weights from an m-grid to a finer n-grid (n % m == 0), continued over face edges through the neighbour
    table. Returns (cells [C,4], weights [C,4])."""
    g, k = make_grid(m), n // m
    f, j, i = np.meshgrid(np.arange(6), np.arange(n), np.arange(n), indexing="ij")
    ci, cj = (i // k).ravel(), (j // k).ravel()
    c = f.ravel() * m * m + cj * m + ci
    fu, fv = ((i % k + .5) / k - .5).ravel(), ((j % k + .5) / k - .5).ravel()
    su, sv = np.where(fu >= 0, 0, 1), np.where(fv >= 0, 2, 3)
    cu, cv = g.nbr[c, su], g.nbr[c, sv]
    # the diagonal cell: step sideways while still on the home face so the axes keep their meaning
    inside_u = (cu // (m * m)) == f.ravel()
    diag = np.where(inside_u, g.nbr[cu, sv], g.nbr[cv, su])
    au, av = np.abs(fu), np.abs(fv)
    up_i = np.stack([c, cu, cv, diag], 1)
    up_w = np.stack([(1 - au) * (1 - av), au * (1 - av), (1 - au) * av, au * av], 1)
    return up_i.astype(np.int32), up_w.astype(np.float32)


@functools.lru_cache(maxsize=8)
def halo(m):
    """[6,m+2,m+2] the cells of each face with a rim borrowed from its neighbours."""
    nb = make_grid(m).nbr.reshape(6, m, m, 4)
    h = np.zeros((6, m + 2, m + 2), np.int32)
    h[:, 1:-1, 1:-1] = np.arange(6 * m * m).reshape(6, m, m)
    h[:, 1:-1, -1], h[:, 1:-1, 0] = nb[:, :, -1, 0], nb[:, :, 0, 1]
    h[:, -1, 1:-1], h[:, 0, 1:-1] = nb[:, -1, :, 2], nb[:, 0, :, 3]
    for y, yi in ((0, 1), (-1, -2)):                                # three cells meet at a cube corner: borrow one of them
        for z in (0, -1):
            h[:, y, z] = h[:, yi, z]
    return h


@functools.lru_cache(maxsize=8)
def toward(n):
    """[C,4,3] unit direction from each cell to its neighbours."""
    g = make_grid(n)
    d = g.xyz[g.nbr] - g.xyz[:, None]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


@functools.lru_cache(maxsize=8)
def aloft(n) -> Aloft:
    m = air_n(n)
    k = n // m
    g, gf = make_grid(m), make_grid(n)
    x = g.xyz.astype(np.float64)
    z = np.array([0, 0, 1.0])
    e = np.cross(z, x)
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    no = np.cross(x, e)
    a = g.area / RADIUS_KM ** 2
    ang = g.dist / RADIUS_KM
    d = x[g.nbr] - x[:, None]
    chord = d / np.linalg.norm(d, axis=-1, keepdims=True)
    edge = np.sqrt(a[:, None] * a[g.nbr]) / ang
    # least-squares gradient in the tangent plane, back in 3-D
    en = np.stack([np.einsum("akx,ax->ak", chord, e), np.einsum("akx,ax->ak", chord, no)], -1) * ang[..., None]
    pin = np.linalg.pinv(en)                                         # [A,2,4]
    grad = np.einsum("ax,ak->axk", e, pin[:, 0]) + np.einsum("ax,ak->axk", no, pin[:, 1])
    r = np.random.RandomState(7)

    def waves(lo, hi):
        v = r.normal(size=(N_WAVES, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return np.cos(x @ (v * r.uniform(lo, hi, (N_WAVES, 1))).T + r.uniform(0, 2 * np.pi, N_WAVES)) * np.sqrt(2 / N_WAVES)
    p = (np.sin(g.lat) + 1) / 2 * N_BANDS - .5
    b = np.maximum(0, 1 - np.abs(np.clip(p, 0, N_BANDS - 1)[:, None] - np.arange(N_BANDS)))
    b0 = np.clip(np.floor(np.clip(p, 0, N_BANDS - 1)), 0, N_BANDS - 2).astype(np.int32)
    two = np.stack([b0, b0 + 1])
    bm = (b * a[:, None]).T
    bm /= np.maximum(bm.sum(1, keepdims=True), 1e-9)
    c = np.arange(6 * n * n)
    c = (c // (n * n)) * m * m + (c // n % n) // k * m + (c % n) // k
    af = gf.area.astype(np.float64)
    ac = np.bincount(c, af, minlength=6 * m * m)
    f32 = lambda q: np.asarray(q, np.float32)
    lap = f32(edge / ang / a[:, None]).T
    return Aloft(f32(x), f32(g.lat), f32(e), f32(no), g.nbr, f32(chord.transpose(1, 2, 0)), f32(edge / a[:, None]).T,
                 lap, lap[0] + lap[1] + lap[2] + lap[3], f32(grad.transpose(2, 1, 0)), f32(a / a.sum()), f32(waves(1.5, 4.5)), f32(waves(5, 11)),
                 two, f32(np.take_along_axis(b.T, two, 0)), f32(bm), f32(af / ac[c]))


def around(x, n):
    """x at the +i, -i, +j, -j neighbours of every cell: [..., C] -> [..., C, 4]. Same as x[..., g.nbr] but only the face edges
    are looked up; the rest is a shifted copy, which is several times faster."""
    lead = x.shape[:-1]
    nb = make_grid(n).nbr.reshape(6, n, n, 4)
    f = x.reshape(*lead, 6, n, n)
    e = lambda c: x[..., c]
    return jnp.stack([
        jnp.concatenate([f[..., :, 1:], e(nb[:, :, -1:, 0])], -1), jnp.concatenate([e(nb[:, :, :1, 1]), f[..., :, :-1]], -1),
        jnp.concatenate([f[..., 1:, :], e(nb[:, -1:, :, 2])], -2), jnp.concatenate([e(nb[:, :1, :, 3]), f[..., :-1, :]], -2)],
        -1).reshape(*lead, 6 * n * n, 4)


@functools.lru_cache(maxsize=8)
def _rim(n):
    """(places of the rim in faces of n+2 by n+2 cells, the cells that belong there)."""
    nb = make_grid(n).nbr.reshape(6, n, n, 4)
    at = np.arange(6 * (n + 2) ** 2).reshape(6, n + 2, n + 2)
    sides = [(at[:, 1:-1, -1], nb[:, :, -1, 0]), (at[:, 1:-1, 0], nb[:, :, 0, 1]), (at[:, -1, 1:-1], nb[:, -1, :, 2]), (at[:, 0, 1:-1], nb[:, 0, :, 3])]
    return tuple(np.concatenate([s[i].ravel() for s in sides]).astype(np.int32) for i in (0, 1))


def beside(x, n):
    """x [C] at the +i, -i, +j, -j neighbours, as four arrays [6,n,n]. Same as `around`, but every one of the four is a piece of one
    slightly larger map, so sums over neighbours run along memory. Fields shaped [C] and [6,n,n] hold the same cells: see `faces`."""
    at, cells = _rim(n)
    h = jnp.pad(x.reshape(6, n, n), ((0, 0), (1, 1), (1, 1)))
    h = h.reshape(-1).at[at].set(x.reshape(-1)[cells], unique_indices=True).reshape(6, n + 2, n + 2)
    return h[:, 1:-1, 2:], h[:, 1:-1, :-2], h[:, 2:, 1:-1], h[:, :-2, 1:-1]


def faces(x, n):
    return x.reshape(*x.shape[:-1], 6, n, n)


def add4(f):
    """f(0) + f(1) + f(2) + f(3), always in that order."""
    return f(0) + f(1) + f(2) + f(3)


def rise(x, grad, m):
    """[3][6,m,m] the gradient of x from its differences with the neighbours. grad: Aloft.grad."""
    x, g = faces(x, m), faces(grad, m)
    d = [b - x for b in beside(x, m)]
    return [add4(lambda k: g[k, i] * d[k]) for i in range(3)]


def coarse(x, al, n):
    """Area-weighted mean of a fine field over each coarse cell."""
    m = air_n(n)
    k = n // m
    if k == 1:
        return x
    return (x * al.share).reshape(6, m, k, m, k).sum((2, 4)).reshape(-1)


def fine(x, al):
    """Smooth interpolation of coarse fields [..., A] to fine cells [..., C]."""
    return finer(x, round((al.share.shape[0] / 6) ** .5))


def finer(x, n):
    """Smooth interpolation of fields [..., 6*m*m] to n cells per face edge, n a multiple of m."""
    m = round((x.shape[-1] / 6) ** .5)
    if m == n:
        return x
    k, C = n // m, 6 * n * n
    lead = x.shape[:-1]
    h = x[..., halo(m)]                                             # [..., 6, m+2, m+2]

    def along(h):                                                   # interpolate the last axis, m+2 -> m*k
        cols = []
        for s in range(k):
            u = (s + .5) / k - .5
            o, r = (0, 1 + u) if u < 0 else (1, u)
            cols.append(h[..., o:o + m] * (1 - r) + h[..., o + 1:o + 1 + m] * r)
        return jnp.stack(cols, -1).reshape(*h.shape[:-1], m * k)
    y = along(jnp.swapaxes(along(h), -1, -2))
    return jnp.swapaxes(y, -1, -2).reshape(*lead, C)


def noise(key, t, period, basis, fields):
    """Smooth random fields [fields, A], about unit variance, that change over `period` weeks. A pure function of time,
    so weather keeps its memory without any extra state and any week can be replayed on its own."""
    i = jnp.floor(t / period).astype(jnp.int32)
    f = t / period - i
    s = f * f * (3 - 2 * f)
    co = [jax.random.normal(jax.random.fold_in(key, i + d), (fields, N_WAVES)) for d in (0, 1)]
    c = (co[0] * (1 - s) + co[1] * s) / jnp.sqrt((1 - s) ** 2 + s * s)
    return c @ basis.T


def orbit(causes, t):
    """(sun's declination rad, brightness factor from distance). Week 0 is the northern spring equinox."""
    e = jnp.clip(causes.ecc, 0, .6)
    peri = 2 * jnp.pi * jnp.mod((causes.seed % 100003).astype(jnp.float32) * .6180339 + .79, 1.0)   # season of closest approach
    kep = lambda nu: 2 * jnp.arctan2(jnp.sqrt(1 - e) * jnp.sin(nu / 2), jnp.sqrt(1 + e) * jnp.cos(nu / 2))
    E0 = kep(-peri)
    year = 52.0 * jnp.maximum(causes.year_scale, .05)
    M = E0 - e * jnp.sin(E0) + 2 * jnp.pi * jnp.mod(t / year, 1.0)
    E = M + e * jnp.sin(M)
    for _ in range(6):
        E = E - (E - e * jnp.sin(E) - M) / (1 - e * jnp.cos(E))
    nu = 2 * jnp.arctan2(jnp.sqrt(1 + e) * jnp.sin(E / 2), jnp.sqrt(1 - e) * jnp.cos(E / 2))
    decl = jnp.arcsin(jnp.sin(jnp.deg2rad(causes.tilt)) * jnp.sin(nu + peri))
    return decl, 1 / (1 - e * jnp.cos(E)) ** 2


def sunlight(lat, decl):
    """(day-mean share of the full beam, sine of the sun's noon height)."""
    a, b = jnp.sin(lat) * jnp.sin(decl), jnp.cos(lat) * jnp.cos(decl)
    H = jnp.arccos(jnp.clip(-a / jnp.maximum(b, 1e-6), -1, 1))
    return jnp.maximum((H * a + b * jnp.sin(H)) / jnp.pi, 0), jnp.maximum(a + b, 0)


def q_sat(T):
    """mm of water a column of air can hold at temperature T."""
    return 9.0 * jnp.exp(.07 * jnp.clip(T, -70, 55))


def lapse(causes):
    return .0065 * jnp.clip(causes.gravity / 9.8, .3, 2.2)          # C per m


# --- heat -------------------------------------------------------------------------------------------------------------
def heat(T0, cap, absorbed, causes, al, n):
    """One implicit week of the energy balance. T0: sea-level temperature of each fine cell, cap: heat capacity in
    W week/m2/K, absorbed: W/m2. Ground trades heat with the air above it; the air spreads it over the globe.
    Returns (new T, air temperature on the coarse grid)."""
    m = air_n(n)
    air = causes.air / 1.2
    hot = jnp.maximum(T0 - 32, 0)
    B = 2.0 + .16 * hot                                             # hotter ground radiates faster than linearly
    olr = 204 - 14 * jnp.log(air) + 2.0 * T0 + .08 * hot ** 2       # thicker air is a thicker blanket
    A = olr - B * T0
    K = 15 * jnp.sqrt(air)
    den = cap + B + K
    rhs = cap * T0 + absorbed - A
    a = coarse(K * (cap + B) / den, al, n)
    b = coarse(K * rhs / den, al, n)
    # Spin stops heat reaching the poles: fast spinners have sharp climate zones, slow ones are even.
    D = jnp.clip(.74 * air * (causes.day_hours / 24) ** .8, .15, 3.0)
    lap = D * faces(al.lap, m)
    a, b, x = faces(a, m), faces(b, m), faces(coarse(T0, al, n), m)
    diag = a + add4(lambda k: lap[k])
    lo = jnp.min(a / diag)

    def rest(x):
        q = beside(x, m)
        return (b - (diag * x - add4(lambda k: lap[k] * q[k]))) / diag
    # Chebyshev iteration on the diagonally scaled system; eigenvalues lie in [lo, 2 - lo].
    delta = 1 - lo
    rho = delta
    r = rest(x)
    d = r

    def polish(_, c):                                               # looped, not unrolled: far quicker to compile
        x, r, d, rho = c
        x = x + d
        r = rest(x)
        rho1 = 1 / (2 / delta - rho)
        return x, r, rho1 * rho * d + 2 * rho1 / delta * r, rho1
    x, _, d, _ = jax.lax.fori_loop(0, 28, polish, (x, r, d, rho))
    x = (x + d).reshape(-1)
    return (rhs + K * fine(x, al)) / den, x


# --- wind -------------------------------------------------------------------------------------------------------------
def winds(Ta, causes, al, press):
    """Surface wind [3,A] in m/s as a tangent vector. Bands from the planet's spin, plus flow from cold to warm places
    (sea breezes and monsoons on a continental scale) and drifting highs and lows, all turned by the spin."""
    m = round((Ta.shape[0] / 6) ** .5)
    spin = 24 / jnp.clip(causes.day_hours, 4, 400)
    width = jnp.deg2rad(jnp.clip(31 * spin ** -.35, 14, 82))        # width of one overturning cell
    zone = al.band_mean @ Ta
    zl = jnp.arcsin((jnp.arange(N_BANDS) + .5) / N_BANDS * 2 - 1)
    p = jax.nn.softmax(zone / 3.0)
    warm_belt = jnp.clip((p * zl).sum(), -.8, .8)                   # latitude of the warmest belt, lags the sun
    s = al.lat - warm_belt * (1 - jnp.abs(al.lat) / (jnp.pi / 2)) * .75
    x = jnp.pi * jnp.abs(s) / width
    # poleward contrast of each hemisphere drives the strength of its winds
    con = lambda pole: jnp.clip((zone.max() - pole) / 45, .25, 1.6)
    drive = jnp.where(al.lat > 0, con(zone[-1]), con(zone[0]))
    taper = jnp.minimum(1, jnp.cos(al.lat) * 2.2)
    turn = spin / (spin + .25)
    u = -9.0 * jnp.sin(x) * drive * taper * turn
    v = -jnp.sign(s) * jnp.sin(x) * drive * taper * (3.2 + 3 * (1 - turn))
    eddy = Ta - (al.band_w[0] * zone[al.band[0]] + al.band_w[1] * zone[al.band[1]])
    push = .9 * jnp.clip(eddy, -18, 18) - 4.2 * press
    f = [q.reshape(-1) for q in rise(push, al.grad, m)]
    # f points up the warmth gradient (down the pressure gradient). Spin turns the flow to the right in the north.
    cor = jnp.sin(al.lat) * spin * 2.2
    ca, sa = 1 / jnp.sqrt(1 + cor ** 2), cor / jnp.sqrt(1 + cor ** 2)
    X = al.xyz.T
    turned = [X[1] * f[2] - X[2] * f[1], X[2] * f[0] - X[0] * f[2], X[0] * f[1] - X[1] * f[0]]
    f = [.42 * (p * ca - q * sa) for p, q in zip(f, turned)]
    mag = jnp.sqrt((f[0] ** 2 + f[1] ** 2 + f[2] ** 2) + 1e-6)
    return jnp.stack([u * al.east[:, i] + v * al.north[:, i] + f[i] * 12 / (12 + mag) for i in range(3)])


# --- vapour and rain --------------------------------------------------------------------------------------------------
def vapour(evap, V, T_real, h, wet, Ta, al, sweeps=(14, 14, 16)):
    """Carry vapour (mm) down the wind until it rains out. evap: mm/week entering each column. h: ground height the air
    must climb. Returns (rain mm/week, humidity 0..1). Solves the steady balance, entering = leaving, by a few sweeps on
    ever finer grids, because vapour crosses half the globe within a week."""
    m = round((h.shape[0] / 6) ** .5)
    qs = q_sat(T_real)
    if len(sweeps) > 1 and m % 2 == 0 and m >= 12:
        half = lambda x: x.reshape(6, m // 2, 2, m // 2, 2).mean((2, 4)).reshape(-1)
        _, rh = vapour(half(evap), jnp.stack([half(x) for x in V]), half(T_real), half(h), half(wet), half(Ta), aloft(m // 2), sweeps[:-1])
        i, w = stencil(m, m // 2)
        q = (rh[i] * w).sum(-1) * qs
    else:
        q = .55 * qs
    evap, V, h, wet, q, qs = (faces(x, m) for x in (evap, V, h, wet, q, qs))
    chord, side, lap = (faces(x, m) for x in (al.chord, al.out, al.lap))
    there = [beside(v, m) for v in V]
    # rad/week towards neighbour k
    speed = jnp.stack([((V[0] + there[0][k]) * .5 * chord[k, 0] + (V[1] + there[1][k]) * .5 * chord[k, 1] + (V[2] + there[2][k]) * .5 * chord[k, 2]) * MS_TO_RAD_WEEK
                       for k in range(4)])
    climb = jnp.stack([x - h for x in beside(h, m)])
    open_ = jnp.exp(-jnp.abs(climb) / 2500)                         # most vapour hugs the ground and is turned aside by a wall
    mix = .05 * lap * open_ ** 1.5
    leave = jnp.maximum(speed, 0) * side * open_ + mix
    enter = jnp.maximum(-speed, 0) * side * open_ + mix
    wring = .85 * (1 - jnp.exp(jnp.minimum(climb, 0) / 2200))       # climbing air drops its water
    lift = jnp.clip(-add4(lambda k: speed[k] * side[k]) * .20, -.75, 1.0)      # air converging must rise, spreading air sinks
    slope = rise(Ta, al.grad, m)
    lift = lift + .9 * jnp.clip(jnp.sqrt(slope[0] ** 2 + slope[1] ** 2 + slope[2] ** 2) / 45, 0, 1.3)     # warm air rides up over cold at fronts
    out = add4(lambda k: leave[k])
    keep, drop = enter * (1 - wring), enter * wring
    evap, out, keep, drop, lift, q = jax.lax.optimization_barrier((evap, out, keep, drop, lift, q))
    pull = (1 + lift) * wet

    def rate(q):                                                    # share of the column rained out per week
        return (.05 + 1.7 * jnp.clip(q / qs, 0, 2) ** 2) * pull

    def sweep(_, c):
        # Second-order relaxation: each sweep also leans on the one before last, which carries news across the grid in
        # about the square root of the number of plain sweeps. Rain is linearised about the last guess (Newton),
        # because it grows as the cube of humidity and would otherwise overshoot.
        q, old = c
        heavy = 3.4 * jnp.clip(q / qs, 0, 2) ** 2 * pull
        near = beside(q, m)
        new = (evap + add4(lambda k: keep[k] * near[k]) + heavy * q) / (out + rate(q) + heavy)
        return jnp.maximum(LEAN * new + (1 - LEAN) * old, 0), q
    q, old = jax.lax.fori_loop(0, sweeps[-1], sweep, (q, q))
    q = .5 * (q + old)
    near = beside(q, m)
    return (rate(q) * q + add4(lambda k: drop[k] * near[k])).reshape(-1), jnp.clip(q / qs, 0, 1).reshape(-1)


def storms(key, t, V, Ta, sea, al):
    """Storms live three weeks and drift with the wind they were born in. Tropical ones feed on warm sea; the others on
    the clash of warm and cold air. Returns (extra rain factor, extra wind m/s) on the coarse grid."""
    i = jnp.floor(t / 3).astype(jnp.int32)
    age = t - 3.0 * i
    k = jax.random.split(jax.random.fold_in(key, i), 3)
    xyz, lat, grad, nbr = (jnp.asarray(q) for q in (al.xyz, al.lat, al.grad, al.nbr))   # indexed by traced cells
    c = jax.random.randint(k[0], (N_STORMS,), 0, al.xyz.shape[0])
    size = jax.random.uniform(k[1], (N_STORMS,), minval=.09, maxval=.2)
    luck = jax.random.uniform(k[2], (N_STORMS,))
    clash = jnp.linalg.norm((grad[:, :, c] * (Ta[nbr[c]] - Ta[c][:, None]).T[:, None]).sum(0), axis=0)
    tropical = jnp.clip((Ta[c] - 25) / 4, 0, 1) * sea[c] * jnp.clip(jnp.abs(lat[c]) * 8, 0, 1)
    power = luck ** 2 * jnp.maximum(1.3 * tropical, jnp.clip(clash / 45 - .25, 0, 1))
    x = xyz[c] + V[:, c].T * MS_TO_RAD_WEEK * .5 * (age - 1)
    x = x / jnp.linalg.norm(x, axis=-1, keepdims=True)
    d2 = 2 * (1 - (x[:, :1] * xyz[:, 0] + x[:, 1:2] * xyz[:, 1] + x[:, 2:] * xyz[:, 2]))           # [storm, cell]
    shape = power[:, None] / (1 + d2 / size[:, None] ** 2) ** 3
    return 4.0 * shape.sum(0), 16.0 * shape.max(0)
