"""A close look at one spot: who lives there, what stands there, and the ground and weather around it."""
import math
import jax
import numpy as np
from ..core import config as K
from ..core.grid import make_grid
from ..core.names import JOBS, TEMPERS

MAX_PEOPLE, MAX_CELLS = 400, 3000


def _f(x, n=4):
    x = float(x)
    return float(f"{x:.{n}g}") if math.isfinite(x) else 0.


def detail(w, cell, radius_km, designs=None, cast=None, sites=None):
    """JSON-ready. Names come from the recording's own files where it has them, else from history.names."""
    g = make_grid(round((w.land.height.shape[0] / 6) ** .5))        # the run on show may be of another size than new planets
    d = np.linalg.norm(g.xyz.astype(np.float64) - g.xyz[cell], axis=1)
    km = 2 * K.RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))
    s, p, lib = jax.device_get((w.sites, w.ppl, dict(step=w.lib.step, maker=w.lib.maker_uid, alive=w.lib.alive)))
    step, seed = int(w.step), int(w.causes.seed)
    D = w.lib.alive.shape[0]
    lasting = {(x["id"] % D, x["step"]): (x["id"], x["name"]) for x in designs or []}
    rows = np.flatnonzero(s.alive & (km[np.clip(s.cell, 0, None)] <= max(radius_km, 1.)))
    rows = rows[np.argsort(km[s.cell[rows]], kind="stable")][:64]

    def uid_of(r):
        return int(p.uid[r]) if r >= 0 else -1

    def person_name(r):
        u = int(p.uid[r])
        known = (cast or {}).get(str(u), {}).get("name")
        return known or _names().person(u, float(p.folk[r]), seed)

    def machine(r, k):
        q = int(s.machine[r, k])
        i, name = lasting.get((q, int(lib["step"][q])), (-1, None))
        return {"slot": q, "design": i, "name": name, "count": _f(s.count[r, k]), "wear": _f(s.wear[r, k], 3)}
    out_sites = []
    for r in rows:
        u = int(s.uid[r])
        stock = np.flatnonzero(s.stock[r] > 1e-3)
        out_sites.append({
            "uid": u, "cell": int(s.cell[r]), "km": _f(km[s.cell[r]]), "pop": int(s.pop[r]), "founded": int(s.founded[r]),
            "name": (sites or {}).get(str(u), {}).get("name") or _names().site(u, 0., seed), "head_uid": uid_of(int(s.head[r])),
            "house": _f(s.house[r]), "warm": _f(s.warm[r], 3), "fed": _f(s.fed[r], 3),
            "stock": {int(m): _f(s.stock[r, m]) for m in stock}, "value": {int(m): _f(s.value[r, m], 3) for m in stock},
            "labour": {j: _f(x, 3) for j, x in zip(JOBS, s.labour[r]) if x > 0},
            "output": [_f(x, 3) for x in s.output[r]], "want": [_f(x, 3) for x in s.want[r]],
            "machines": [machine(r, k) for k in range(K.MACHINE_SLOTS) if s.machine[r, k] >= 0 and s.count[r, k] > 0],
            "links": [{"site_uid": int(s.uid[t]), "weeks": _f(c, 3), "t": _f(q, 3)}
                      for t, c, q in zip(s.link[r], s.cost[r], s.traded[r]) if t >= 0]})
    here = np.flatnonzero(p.alive & np.isin(p.site, rows))
    total = len(here)
    here = here[np.argsort(-p.rank[here], kind="stable")][:MAX_PEOPLE]
    bits = np.unpackbits(np.ascontiguousarray(p.know[here]).view(np.uint8), axis=1, bitorder="little")[:, :D] & lib["alive"][None]
    people = [{"uid": int(p.uid[r]), "name": person_name(r), "site_uid": int(s.uid[p.site[r]]), "job": int(p.job[r]),
               "age": _f((step - int(p.born[r])) / K.STEPS_PER_YEAR, 3), "health": _f(p.health[r], 3), "folk": _f(p.folk[r]),
               "leader_uid": uid_of(int(p.leader[r])), "rank": int(p.rank[r]), "trust": _f(p.trust[r], 3), "mum": int(p.mum[r]),
               "fame": _f(p.fame[r], 3), "temper": {t: _f(x, 2) for t, x in zip(TEMPERS, p.temper[r])},
               "skill": {j: _f(x, 2) for j, x in zip(JOBS[1:], p.skill[r][1:]) if x > .05},
               "knows": [lasting.get((int(q), int(lib["step"][q])), (-1,))[0] for q in np.flatnonzero(bits[k])][:64]}
              for k, r in enumerate(here)]
    near = np.flatnonzero(km <= max(radius_km, 1.))
    if not len(near):
        near = np.array([cell])
    near = near[np.argsort(km[near], kind="stable")][:MAX_CELLS]
    fields = dict(height=w.land.height, stress=w.land.stress, soil=w.land.soil, temp=w.sky.temp, rain=w.sky.rain, wind=w.sky.wind,
                  uv=w.sky.uv, flow=w.water.flow, speed=w.water.speed, moist=w.water.moist, lake=w.water.lake,
                  forest=w.life.forest, game=w.life.game, farm=w.life.farm, crop=w.life.crop)
    cells = {k: [_f(x) for x in np.asarray(v)[near]] for k, v in fields.items()}
    ore = np.asarray(w.land.ore)[near]
    return {"step": step, "cell": int(cell), "radius_km": _f(radius_km), "sites": out_sites, "people": people,
            "people_total": total, "cells": {"cell": near.tolist(), "down": np.asarray(w.land.down)[near].tolist(), **cells,
                                             "ore": [[_f(x, 3) for x in row] for row in ore]}}


def _names():
    try:
        from ..history import names
        return names
    except ImportError:                          # FALLBACK until `history` is there
        class plain:
            person = staticmethod(lambda u, folk, seed: f"Person {u}")
            site = staticmethod(lambda u, folk, seed: f"Place {u}")
        return plain
