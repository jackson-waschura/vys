"""Falling rocks. Crater and blast sizes follow Collins, Melosh & Marcus (2005); constants tuned for a planet only
300 km in radius are marked."""
import numpy as np

ROCK, CRUST, SEA = 3000., 2700., 1000.   # kg/m3
MEGATON = 4.184e15                       # J
SIN = np.sin(np.pi / 4)                  # the likeliest angle


def transient(d, v, gravity, target):
    """Diameter (m) of the first cavity for a rock d metres wide arriving at v m/s."""
    return 1.161 * (ROCK / target) ** (1 / 3) * d ** .78 * v ** .44 * gravity ** -.22 * SIN ** (1 / 3)


def crater(tc, gravity):
    """(rim radius km, depth km) once the walls have slumped. Big ones end up wide and shallow."""
    tc = tc / 1000
    turn = 3.2 * 9.8 / gravity           # km: above this a crater collapses
    final = 1.25 * tc
    if final > turn:
        final = 1.17 * tc ** 1.13 / turn ** .13
        return final / 2, min(.4 * final ** .3, .2 * final)
    return final / 2, .2 * final


def rock_for(radius_km, v, gravity):
    """The rock (m) that leaves a crater this wide on land."""
    lo, hi = 1., 20000.
    for _ in range(60):
        mid = (lo * hi) ** .5
        lo, hi = (mid, hi) if crater(transient(mid, v, gravity, CRUST), gravity)[0] < radius_km else (lo, mid)
    return (lo * hi) ** .5


def energy(d, v):
    return ROCK * np.pi / 6 * d ** 3 * v ** 2 / 2


def through_water(d, v, depth):
    """Speed left when the rock reaches the seabed."""
    return v * float(np.exp(-3 * SEA * .877 * depth / (2 * ROCK * d * SIN)))


def blast_km(e):
    """Distance at which the shock still flattens houses (about 0.35 bar)."""
    return 4.6 * (e / MEGATON) ** (1 / 3)


def dust(e):
    """Share of the whole sky darkened. TUNED: 500 m dims it by a fifth, 1 km by half, 2 km and more ends most summers."""
    return 1 - float(np.exp(-(e / 4.8e20) ** .6))


def magnitude(e):
    return .67 * float(np.log10(max(e, 1.))) - 5.87


def bowl(km, area, cell_km, radius, depth):
    """(excavated m, thrown-out m, share of the crater floor) per cell. A crater narrower than a cell is spread over that
    cell at its true volume; what lands outside is nine tenths of what was dug, the rest is the dust."""
    r = max(radius, .75 * cell_km)
    x = km / r
    hole = np.where(x < 1, 1 - x ** 2, 0) * depth * 1000 * (radius / r) ** 2
    dug = (hole * area).sum()
    out = np.where(x < .8, 0, np.where(x < 1, (x - .8) / .2, np.maximum(x, 1.) ** -3)) * (x < 8)
    total = (out * area).sum()
    if total <= 0:                       # the grid is so coarse that even the blanket stays inside one cell
        near = (km > 0) & (km <= np.partition(km, 4)[4])
        out, total = near * 1., (near * area).sum()
    return hole, out * .9 * dug / total, np.clip(1 - x ** 2, 0, 1)
