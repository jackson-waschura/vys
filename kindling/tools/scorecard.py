#!/usr/bin/env python
"""The yardstick: run whole planets and count what happened, or read an existing recording.

  tools/heavy.sh nice .venv/bin/python tools/scorecard.py --seeds 1 2 3 --tier test --years 80 --out runs/score/mine.json
  python tools/scorecard.py --show runs/score/mine.json
  python tools/scorecard.py --compare runs/score/base.json runs/score/mine.json
  python tools/scorecard.py --recording runs/inv7 [--out f.json]

A run stops by itself after --minutes (14) so that others get their turn, saves, and says so (exit code 3); the same
command carries on where it stopped. Killing it loses at most --save-years of work. Saved work is only reused while the
simulation's source is unchanged. --twins N reruns the first N planets with other dice (same planet, same founders, same
climate, other luck): the yardstick for how much of any difference is chance.

How things are measured is written beside each measure in LINES and in the functions that compute them.
"""
import argparse
import base64
import collections
import contextlib
import hashlib
import inspect
import json
import math
import os
import pickle
import resource
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))

import jax
import jax.numpy as jnp
import numpy as np

from kindling import economy, lead, people, world
from kindling.core import config as K
from kindling.core.names import E, EFFECTS, EVENTS, JOBS, PART, PROCESSES
from kindling.economy import machines, make, needs, recipes
from kindling.economy.blend import weights
from kindling.history import store
from kindling.lead import raid
from kindling.people.bodies import CAUSES

MEASURES = 2             # raise it when what is counted changes, so that saved work is not mixed
YEAR, SEASON = K.STEPS_PER_YEAR, K.STEPS_PER_SEASON
GROWN = 15               # years
PEOPLE_MIN = 12          # a leader and followers together, from which on a tree counts as a people
PEOPLE_END = 6           # and below which it no longer does, so that one death does not end and restart it
SOURCES = ["people", "river", "wind", "fire", "people and fire", "nothing moving"]
FATES = ["moved away to a new place", "joined another town", "taken or driven out by raiders", "hunger", "cold", "illness",
         "violence", "other deaths"]
_CAUSE_FATE = np.array([FATES.index(c) if c in FATES else FATES.index("other deaths") for c in CAUSES])
STUFF = ["fibre", "cord", "clay", "salt", "ore", "metal", "glass", "coal", "ash", "meal", "timber", "composite", "powder", "stone", "rock"]
LIVING = ["wood", "fibre", "grain", "meat"]


# ------------------------------------------------------------------------------------------------ watching a week go by

@contextlib.contextmanager
def tapped(taps):
    """While the step is being traced, let `look(arguments by name, result)` see some of its inner functions at work.
    Nothing it returns goes back into the simulation."""
    old = []
    for mod, name, look in taps:
        f = getattr(mod, name)
        old.append((mod, name, f))

        def g(*a, _f=f, _look=look, **k):
            out = _f(*a, **k)
            _look(inspect.signature(_f).bind(*a, **k).arguments, out)
            return out
        setattr(mod, name, g)
    try:
        yield
    finally:
        for mod, name, f in old:
            setattr(mod, name, f)


def _by_design(x, d, on, D):
    """[S,6,...] summed into [D,...]"""
    seg = jnp.where(on, d, D).reshape(-1)
    return jax.ops.segment_sum(x.reshape(seg.shape[0], *x.shape[2:]), seg, D + 1)[:D]


def _sources(w, n, d):
    """[S,6,6] share of each machine's turning that comes from each of SOURCES, and its power in W a copy [S,6]. What a
    machine would still turn in calm air and still water is people's or the fire's; river and wind get what they add."""
    prof, cell = w.lib.prof, n.cell
    p = lambda speed, wind: jnp.einsum("sp,skp->sk", weights(speed, wind, n.temp), prof.power[d])
    v, u = w.water.speed[cell], w.sky.wind[cell]
    still, breeze = jnp.zeros_like(v), jnp.ones_like(u)
    calm = p(still, breeze)
    river, wind = jnp.maximum(p(v, breeze) - calm, 0), jnp.maximum(p(still, u) - calm, 0)
    part = w.lib.design.part.reshape(w.lib.alive.shape[0], -1)
    has = lambda k: (part == PART[k]).any(1)[d]
    burns, hands = prof.fuel[d].max(-1) > 1, has("handle")
    engine = burns & has("piston")
    k = jnp.where(hands & engine, 4, jnp.where(hands, 0, jnp.where(burns, 3, 5)))
    x = jax.nn.one_hot(k, len(SOURCES)) * calm[..., None]
    x = x.at[..., 1].add(river).at[..., 2].add(wind)
    total = x.sum(-1, keepdims=True)
    idle = jax.nn.one_hot(jnp.where(burns, 3, 5), len(SOURCES))
    return jnp.where(total > 1e-3, x / jnp.maximum(total, 1e-9), idle), p(v, u)


def watch(w, cfg, luck):
    """One week of the real `world.step`, and what a historian standing beside it would write down. The sums are the same
    ones; compiled together with the notes they may round differently in the last digit, so a planet's story here is
    another possible one than in tools/play.py. luck 0: the planet's own dice; None: the same, untouched even in form."""
    seen, D = {}, cfg.max_designs
    mid = {}

    def ran(a, out):
        w, n = a["w"], a["n"]
        got, hot, cap, _, share, _ = out
        si, lib = w.sites, w.lib
        d = jnp.clip(si.machine, 0)
        on = (si.machine >= 0) & (si.count > 0) & si.alive[:, None] & lib.alive[d]
        copies = jnp.where(on, si.count * share, 0.)
        src, watts = _sources(w, n, d)
        eff = jnp.einsum("sp,skpe->ske", weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp), lib.prof.effect[d])
        eff = eff * copies[..., None]
        # the site's own total is right; share it out by what each machine could give
        eff = eff * (got / jnp.maximum(eff.sum(1), 1e-9))[:, None]
        saved = eff * needs.UNIT
        fire = jax.nn.one_hot(3, len(SOURCES))
        hotwork = jnp.isin(jnp.arange(K.N_EFFECTS), jnp.array([E["warm"], E["smelt"]]))
        burns = (lib.prof.fuel[d].max(-1) > 1)[..., None, None]
        by = jnp.where(hotwork[None, None, :, None] & burns, fire, src[:, :, None, :])                  # [S,6,E,source]
        frame = jnp.argmax(lib.prof.mass[d], -1)                                                        # the stuff a machine is mostly made of
        seen.update(d_copies=_by_design(copies, d, on, D), d_kw=_by_design(watts * copies / 1000, d, on, D),
                    d_saved=_by_design((saved[..., None] * by).sum(3), d, on, D),
                    d_source=_by_design((saved[..., None] * by).sum(2), d, on, D),
                    kw=((watts * copies / 1000)[..., None] * src).sum((0, 1)), saved=(saved[..., None] * by).sum((0, 1, 2)),
                    saved_task=saved.sum((0, 1)), saved_stuff=_by_design(saved.sum(-1), frame, on, K.N_MATS),
                    effect=got.sum(0), hot=hot.max(), charge=jnp.where(hot > needs.OPEN_FIRE, cap, 0.).sum(),
                    needs_furnace=(n.book.out[:, int((recipes.HEATS <= needs.OPEN_FIRE).sum()) - 1] <= 0) & (n.book.out.max(1) > 0))
        mid["before"] = jnp.where(si.alive[:, None], si.stock, 0.)

    def ate(a, out):
        on = a["w"].sites.alive[:, None]
        seen["raw"] = jnp.maximum(jnp.where(on, a["w"].sites.stock, 0.) - mid["before"], 0).sum(0)[:K.N_RAW]

    def worked(a, out):
        on = a["w"].sites.alive[:, None]
        seen["made"] = jnp.maximum(jnp.where(on, out[1] - a["stock"], 0.), 0).sum(0)[K.N_RAW:]

    def wore(a, out):
        mid["worn"] = out[0].sites.machine, out[0].sites.count

    def earned(a, out):
        """After the economy's week: machines added since wear and tear."""
        s, (m, c) = out.sites, mid["worn"]
        new = jnp.where(s.machine >= 0, s.count - jnp.where(m == s.machine, c, 0.), 0.) * s.alive[:, None]
        new = jnp.maximum(new, 0)
        t = w.lib.prof.mass[jnp.clip(s.machine, 0)].sum(-1) / 1000
        seen.update(built=new.sum(), built_t=(new * t).sum())

    def lived(a, out):
        seen.update(p_site_mid=out.ppl.site, p_alive_mid=out.ppl.alive)

    def fought(a, out):
        o = out[-1]
        seen.update(raids=o["go"].sum(), raids_won=o["won"].sum(), conquests=o["taken_by_me"].sum(), captives=o["captive"].sum())

    def dice(m, f):
        def g(*a):
            *rest, key = a
            other = jax.random.fold_in(key, luck)
            return f(*rest, jnp.where(luck > 0, other, key))
        return g

    taps = [(machines, "run", ran), (make, "kitchen", ate), (make, "workshops", worked), (machines, "wear", wore),
            (economy, "step", earned), (people, "step", lived), (raid, "raids", fought)]
    real = [(m, m.step) for m in world.STEPS]
    p, s = w.ppl, w.sites
    try:
        with tapped(taps):
            for m, _ in real if luck is not None else ():
                m.step = dice(m, m.step)
            w2 = world.step(w, cfg)
    finally:
        for m, f in real:
            m.step = f
    q, t = w2.ppl, w2.sites
    died, cause = people.death_of(q)
    boss = lambda p: jnp.where(p.leader >= 0, p.uid[jnp.clip(p.leader, 0)], -1)
    here = jnp.where(t.alive[:, None], t.traded, 0.)
    grown = q.alive & (w2.step - q.born >= GROWN * YEAR)
    seen.update(
        step=w2.step, uid=q.uid, alive=q.alive, site=q.site, leader=q.leader, born=q.born, boss=boss(q),
        cause=jnp.where(died == w.step, cause, 0), s_uid=t.uid, s_alive=t.alive, s_pop=t.pop, s_founded=t.founded, s_fed=t.fed,
        s_warm=t.warm, jobs=jax.ops.segment_sum(grown.astype(jnp.int32), q.job, K.N_JOBS), trade=here.sum(),
        routes=(here > .02).sum(), ev_kind=w2.ev.kind, ev_n=w2.ev.n, d_stamp=jnp.stack([w2.lib.step, w2.lib.maker_uid], 1),
        d_alive=w2.lib.alive)
    return w2, seen


def compile_watch(cfg):
    @jax.jit
    def f(w, luck):
        return jax.lax.scan(lambda w, _: watch(w, cfg, luck), w, length=SEASON)
    return f


# --------------------------------------------------------------------------------------------------- counting over years

def km(lives):
    """Kaplan-Meier: lives = [(years, ended?)]. -> [(years, share still standing)] after each end. Those still standing
    count for as long as they have been watched, and no longer."""
    lives = sorted(lives)
    out, s, i, left = [(0., 1.)], 1., 0, len(lives)
    while i < len(lives):
        t, j, ends = lives[i][0], i, 0
        while j < len(lives) and lives[j][0] == t:
            ends += lives[j][1]
            j += 1
        if ends:
            s *= 1 - ends / left
            out.append((t, s))
        left -= j - i
        i = j
    return out


def survival(lives):
    """What the curve says, and only as far as anything was watched."""
    lives = [(float(a), bool(b)) for a, b in lives]
    if not lives:
        return dict(count=0, ended=0, median=None, median_note="none", at={}, mean_first_20=None)
    curve, longest = km(lives), max(a for a, _ in lives)
    at = lambda y: [s for t, s in curve if t <= y][-1] if y <= longest or curve[-1][1] == 0 else None
    half = next((t for t, s in curve if s <= .5), None)
    ts = [t for t, _ in curve] + [20.]
    mean = sum(s * (min(b, 20) - min(a, 20)) for (a, s), b in zip(curve, ts[1:])) if longest >= 20 or curve[-1][1] == 0 else None
    return dict(count=len(lives), ended=sum(b for _, b in lives), median=half,
                median_note=None if half is not None else f"more than half outlive the {longest:.0f} years watched",
                median_of_ended=float(np.median([a for a, b in lives if b])) if any(b for _, b in lives) else None,
                at={str(y): at(y) for y in (1, 2, 5, 10, 20, 40, 80)}, mean_first_20=mean)


def depths(leader):
    """Steps up to the top of each row's tree, and the top's row."""
    up, d, root = leader.copy(), np.zeros(len(leader), int), np.arange(len(leader))
    while (up >= 0).any():
        i = up >= 0
        root[i], d[i] = up[i], d[i] + 1
        up[i] = leader[up[i]]
    return d, root


class Tally:
    """Everything counted so far, week by week. Plain numbers and arrays, so it can be put away and taken up again."""

    def __init__(self):
        self.weeks = 0
        self.last = None                       # last week's people and towns
        self.year = collections.defaultdict(list)       # one number a year
        self.now = collections.Counter()       # adding up this year
        self.sum = collections.Counter()       # adding up everything
        self.towns = {}                        # uid -> dict
        self.flow = None                       # [S, FATES] people lost lately, fading over a year
        self.cond = None                       # [S, 2] fed, warm lately
        self.deaths = np.zeros(len(CAUSES), int)
        self.raw, self.made = np.zeros(K.N_RAW), np.zeros(K.N_MATS - K.N_RAW)
        self.furnace = np.zeros(K.N_MATS - K.N_RAW, bool)
        self.kw, self.saved = np.zeros(len(SOURCES)), np.zeros(len(SOURCES))
        self.task, self.stuff = np.zeros(K.N_EFFECTS), np.zeros(K.N_MATS)      # the same work by task and by main material
        self.effect, self.jobs = np.zeros(K.N_EFFECTS), np.zeros(K.N_JOBS)
        self.events = np.zeros(len(EVENTS), int)
        self.designs = {}                      # (slot, step, maker) -> dict
        self.peoples, self.of = [], {}         # list of dicts; person uid -> index of the people they are in
        self.ms, self.cpu_ms = [], []

    def start(self, w):
        p, s = w.ppl, w.sites
        g = lambda x: np.asarray(x)
        a, l = g(p.alive), g(p.leader)
        self.last = dict(uid=g(p.uid), alive=a, site=g(p.site), born=g(p.born), leader=l,
                         boss=np.where(l >= 0, g(p.uid)[l.clip(0)], -1), s_uid=g(s.uid), s_alive=g(s.alive))
        self.flow, self.cond = np.zeros((len(s.uid), len(FATES))), np.ones((len(s.uid), 2))
        for i in np.flatnonzero(g(s.alive)):
            self.towns[int(g(s.uid)[i])] = dict(born=int(g(s.founded)[i]), end=None, why=None, peak=int(g(s.pop)[i]))
        self.trees(0, self.last)

    def trees(self, step, x):
        """Once a season: follow each people through time. A people goes on in the tree that holds most of its members,
        as long as most of that tree's old members come from it, whoever leads."""
        rows = np.flatnonzero(x["alive"])
        d, root = depths(x["leader"])
        size = collections.Counter(root[rows].tolist())
        depth = np.zeros(len(root), int)
        np.maximum.at(depth, root[rows], d[rows])
        old_of, uid = self.of, x["uid"]
        shared = collections.defaultdict(collections.Counter)
        for r in rows:
            k = old_of.get(int(uid[r]))
            if k is not None:
                shared[k][int(root[r])] += 1
        came = collections.defaultdict(collections.Counter)
        for k, c in shared.items():
            for t, n in c.items():
                came[t][k] = n
        best = lambda c: min(c, key=lambda z: (-c[z], z))
        goes = {k: best(c) for k, c in shared.items()}
        is_, taken = {}, set()
        for k, t in goes.items():
            if size[t] >= PEOPLE_END and best(came[t]) == k:
                is_[t] = k
                taken.add(k)
        for k, p in enumerate(self.peoples):
            if p["end"] is None and k not in taken:
                n = sum(shared[k].values())
                t = goes.get(k)
                p.update(end=step, why="joined a bigger one" if n and size[t] >= PEOPLE_MIN and shared[k][t] >= .5 * n
                         else "broke up" if n >= PEOPLE_END else "died out")
        for t, n in sorted(size.items()):
            if n >= PEOPLE_MIN and t not in is_:
                is_[t] = len(self.peoples)
                self.peoples.append(dict(born=step, end=None, why=None, peak=n))
        for t, k in is_.items():
            self.peoples[k]["peak"] = max(self.peoples[k]["peak"], size[t])
        self.of = {int(uid[r]): is_[int(root[r])] for r in rows if int(root[r]) in is_}
        n = max(len(rows), 1)
        self.now.update(tree_n=1, trees=len(is_), tree_big=max(size.values(), default=0) / n, tree_deep=max(d[rows], default=0),
                        tree_mean_deep=d[rows].mean() if len(rows) else 0, tree_in=len(self.of) / n)

    def week(self, y):
        """y: one week's notes from `watch`, as numpy arrays."""
        a, step = self.last, int(y["step"])
        self.weeks += 1
        now, tot = self.now, self.sum
        pop = int(y["alive"].sum())
        was, same = a["alive"], a["uid"] == y["uid"]
        assert (same | ~was).all(), "a person's row was reused in the week they died; deaths would be miscounted"
        dead = was & ~y["alive"]
        self.deaths += np.bincount(y["cause"][dead], minlength=len(CAUSES))
        # towns: where did everybody who was there a week ago go?
        S, home = len(y["s_uid"]), a["site"]
        mid = y["p_site_mid"]
        fate = np.full(len(was), -1)
        fate[dead] = _CAUSE_FATE[y["cause"][dead]]
        moved = was & y["p_alive_mid"] & (mid != home) & (mid >= 0)
        fresh = (y["s_founded"] == step - 1) & (y["s_uid"] != a["s_uid"])
        fate[moved] = np.where(fresh[mid[moved]], 0, 1)
        fate[was & y["alive"] & (y["site"] != mid)] = 2
        i = (fate >= 0) & (home >= 0)
        self.flow *= math.exp(-1 / YEAR)
        np.add.at(self.flow, (home[i], fate[i]), 1)
        ended = a["s_alive"] & (~y["s_alive"] | (y["s_uid"] != a["s_uid"]))
        for s in np.flatnonzero(ended):
            t = self.towns[int(a["s_uid"][s])]
            f = self.flow[s]
            t.update(end=step, why=FATES[int(f.argmax())] if f.max() > 0 else "unknown", lost={FATES[k]: round(float(f[k]), 2) for k in np.flatnonzero(f > .05)},
                     fed=round(float(self.cond[s, 0]), 3), warm=round(float(self.cond[s, 1]), 3))
        new = y["s_alive"] & ((y["s_uid"] != a["s_uid"]) | ~a["s_alive"])
        self.flow[new], self.cond[new] = 0, 1
        for s in np.flatnonzero(new):
            self.towns[int(y["s_uid"][s])] = dict(born=int(y["s_founded"][s]), end=None, why=None, peak=0)
        on = np.flatnonzero(y["s_alive"])
        for s in on:
            t = self.towns[int(y["s_uid"][s])]
            t["peak"] = max(t["peak"], int(y["s_pop"][s]))
        self.cond += (np.stack([y["s_fed"], y["s_warm"]], 1) - self.cond) / YEAR
        n = np.where(y["s_alive"], y["s_pop"], 0)
        old = step - y["s_founded"] >= 20 * YEAR
        now.update(weeks=1, person_weeks=pop, fed=(n * y["s_fed"]).sum(), warm=(n * y["s_warm"]).sum(), in_old=(n * old).sum(),
                   towns=len(on), town_people=n.sum())
        # who follows whom
        grown = was & y["alive"] & (step - y["born"] >= GROWN * YEAR)
        change = grown & (a["boss"] != y["boss"])
        # a leader who died this week still holds a row, marked dead
        gone = (a["leader"] >= 0) & ~y["alive"][a["leader"].clip(0)]
        now.update(grown=grown.sum(), change=change.sum(), change_dead=(change & gone).sum(), alone=(grown & (y["boss"] < 0)).sum())
        # industry
        self.raw += y["raw"]
        self.made += y["made"]
        self.furnace |= y["needs_furnace"]
        self.kw += y["kw"]
        self.saved += y["saved"]
        self.task += y["saved_task"]
        self.stuff += y["saved_stuff"]
        self.effect += y["effect"]
        self.jobs += y["jobs"]
        now.update(kw=y["kw"].sum(), saved=y["saved"].sum(), trade=y["trade"], routes=y["routes"], charge=y["charge"], raw=y["raw"].sum(),
                   made=y["made"].sum())
        tot.update(built=float(y["built"]), built_t=float(y["built_t"]), raids=int(y["raids"]), raids_won=int(y["raids_won"]),
                   conquests=int(y["conquests"]), captives=int(y["captives"]), full_weeks=int(y["ev_n"] >= K.EVENTS_PER_STEP))
        now["hot"] = max(now["hot"], float(y["hot"]))
        self.events += np.bincount(y["ev_kind"][:y["ev_n"]], minlength=len(EVENTS))
        use = np.flatnonzero(y["d_copies"] > .01)
        for d in use:
            k = (int(d), *map(int, y["d_stamp"][d]))
            v = self.designs.setdefault(k, dict(first=step, last=step, weeks=0, copies=0., kw=0., saved=np.zeros(K.N_EFFECTS), source=np.zeros(len(SOURCES))))
            v["last"], v["weeks"] = step, v["weeks"] + 1
            for f in ("copies", "kw", "saved", "source"):
                v[f] = v[f] + y[f"d_{f}"][d]
        now["in_use"] += len(use)
        self.last = {k: y[k] for k in self.last}
        if step % SEASON == 0:
            self.trees(step, y)
        if step % YEAR == 0:
            self.close(pop)
        return pop

    def close(self, pop):
        n = self.now
        per = lambda k, by: float(n[k] / n[by]) if n[by] else None
        for k, v in dict(people=pop, fed=per("fed", "town_people"), warm=per("warm", "town_people"), towns=per("towns", "weeks"),
                         in_old=per("in_old", "town_people"), change=52 * per("change", "grown") if n["grown"] else None,
                         change_dead=52 * per("change_dead", "grown") if n["grown"] else None, alone=per("alone", "grown"),
                         trees=per("trees", "tree_n"), tree_big=per("tree_big", "tree_n"), tree_deep=per("tree_deep", "tree_n"),
                         tree_mean_deep=per("tree_mean_deep", "tree_n"), tree_in=per("tree_in", "tree_n"), kw=per("kw", "weeks"),
                         watts=1000 * per("kw", "person_weeks") if n["person_weeks"] else None, saved=per("saved", "grown"),
                         trade=float(n["trade"]), trade_each=52 * per("trade", "person_weeks") if n["person_weeks"] else None,
                         routes=per("routes", "weeks"), hot=float(n["hot"]), charge=float(n["charge"]), raw=float(n["raw"]), made=float(n["made"]),
                         in_use=per("in_use", "weeks"), person_years=n["person_weeks"] / 52).items():
            self.year[k].append(v if v is None or k == "people" else round(float(v), 5))
        self.now = collections.Counter()


def share(x):
    x = np.asarray(x, float)
    return x / x.sum() if x.sum() > 0 else x


def stuff(text):
    """The plain word for a material: 'a soft stone' -> stone, 'an ore that hides metal' -> ore."""
    text = text.replace("hides metal", "").replace("bears a great pull", "").replace("mineral fibre", "mineral")
    return next((s for s in STUFF if s in text), "other")


def kind_of(v):
    """What a machine is for and what drives it, from the work it really did."""
    if v["saved"].sum() <= 0:
        return "idle turning", SOURCES[int(v["source"].argmax())]
    return EFFECTS[int(v["saved"].argmax())], SOURCES[int(v["source"].argmax())]


def result(t, w, years):
    """All measures of one planet from its tally and its last week."""
    from kindling import workshop
    from kindling.materials import describe_material
    y, end = t.year, t.weeks
    py = sum(y["person_years"])

    def mean(k, last=None):
        """Over all years or the last few, each year counting by how many people lived it."""
        v = [(x, n) for x, n in list(zip(y[k], y["person_years"]))[-(last or 0):] if x is not None]
        return round(sum(x * n for x, n in v) / sum(n for _, n in v), 5) if sum(n for _, n in v) else None

    rate = lambda n: round(float(1000 * n / py), 3) if py else None
    lives = lambda xs: [(((x["end"] if x["end"] is not None else end) - x["born"]) / YEAR, x["end"] is not None) for x in xs]
    towns, gone = list(t.towns.values()), [x for x in t.towns.values() if x["end"] is not None]
    tally = lambda xs: dict(collections.Counter(xs).most_common())
    props, src, alive, found = (np.asarray(x) for x in (w.mats.props, w.mats.src, w.mats.alive, w.mats.found))
    text = {i: describe_material(props[i]) for i in np.flatnonzero(alive)}
    tonnes = collections.Counter(wood=t.raw[0], fibre=t.raw[1], grain=t.raw[2], meat=t.raw[3])
    for i in range(K.N_LIVING, K.N_RAW):
        tonnes[f"dug: {stuff(text.get(i, ''))}"] += t.raw[i]
    new = []
    for j in range(K.N_MATS - K.N_RAW):
        i = K.N_RAW + j
        if alive[i]:
            by = PROCESSES[src[i, 2]]
            tonnes[f"made: {stuff(text[i])}"] += t.made[j]
            new.append(dict(slot=i, text=text[i], of=[int(x) for x in src[i, :2]], by=by, year=round(found[i] / YEAR, 1),
                            tonnes=round(float(t.made[j]), 4), needs_furnace=bool(t.furnace[j]),
                            metal="metal" in text[i].replace("hides metal", "")))
    used = []
    lib = w.lib
    built_of = collections.Counter()
    for i in np.flatnonzero(t.stuff > 0):
        built_of[LIVING[i] if i < len(LIVING) else stuff(text.get(int(i), ""))] += float(t.stuff[i])
    stamp = np.stack([np.asarray(lib.step), np.asarray(lib.maker_uid)], 1)
    for k, v in t.designs.items():
        does, by = kind_of(v)
        used.append(dict(id=list(k), does=does, by=by, first=round(v["first"] / YEAR, 1), last=round(v["last"] / YEAR, 1), weeks=v["weeks"],
                         copies=round(v["copies"] / v["weeks"], 3), kw=round(float(v["kw"] / v["weeks"]), 4), saved=round(float(v["saved"].sum() / YEAR), 3)))
    used.sort(key=lambda u: (-u["saved"], u["id"]))
    for u in used[:6]:
        d = u["id"][0]
        if bool(lib.alive[d]) and tuple(stamp[d]) == tuple(u["id"][1:]):
            u["text"] = workshop.describe(jax.tree.map(lambda x: x[d], lib.design), jax.tree.map(lambda x: x[d], lib.prof), w.mats)
    now = [u for u in used if u["last"] * YEAR >= end - YEAR - 1]
    work = collections.Counter()
    for u in used:
        work[f"{u['does']} by {u['by']}"] += u["saved"]
    ev = {k: int(t.events[i]) for i, k in enumerate(EVENTS) if t.events[i]}
    dead = {CAUSES[i]: int(n) for i, n in sorted(enumerate(t.deaths), key=lambda z: -z[1]) if n}
    fallen = [x for x in t.peoples if x["end"] is not None]
    tail = 10
    furnace = [m for m in new if m["needs_furnace"] and m["tonnes"] > 0]
    dug = [k for k in tonnes if k.startswith("dug")]
    return dict(
        people=dict(headcount=y["people"], end=y["people"][-1], extinct=y["people"][-1] == 0, person_years=round(py, 1), fed=mean("fed"), warm=mean("warm"),
                    fed_worst_year=min((x for x in y["fed"] if x is not None), default=None),
                    warm_worst_year=min((x for x in y["warm"] if x is not None), default=None), deaths=dead,
                    deaths_per_1000=rate(int(t.deaths.sum())), deaths_from_want=rate(sum(dead.get(k, 0) for k in ("hunger", "cold")))),
        towns=dict(life=survival(lives(towns)), standing=len(towns) - len(gone), in_old_end=y["in_old"][-1],
                   in_old=mean("in_old", max(len(y["in_old"]) - 20, 0)) if years > 20 else None, why=tally(x["why"] for x in gone),
                   ended_under_3=round(np.mean([l < 3 for l, e in lives(towns) if e]), 3) if gone else None,
                   peak_of_ended=float(np.median([x["peak"] for x in gone])) if gone else None,
                   hungry_before_end=round(np.mean([x["fed"] < .9 for x in gone]), 3) if gone else None,
                   cold_before_end=round(np.mean([x["warm"] < .8 for x in gone]), 3) if gone else None,
                   each=[dict(uid=u, **x) for u, x in t.towns.items()]),
        hierarchy=dict(change=mean("change"), change_by_death=mean("change_dead"), alone=mean("alone"), life=survival(lives(t.peoples)),
                       why=tally(x["why"] for x in fallen), count=mean("trees", tail), biggest=mean("tree_big", tail), deepest=mean("tree_deep", tail),
                       depth=mean("tree_mean_deep", tail), in_one=mean("tree_in", tail), raids=t.sum["raids"], raids_won=t.sum["raids_won"],
                       conquests=t.sum["conquests"], captives=t.sum["captives"], splits=ev.get("split", 0), merges=ev.get("merge", 0),
                       raids_per_1000=rate(t.sum["raids"]), conquests_per_1000=rate(t.sum["conquests"]), splits_per_1000=rate(ev.get("split", 0)),
                       merges_per_1000=rate(ev.get("merge", 0))),
        industry=dict(tonnes={k: round(float(v), 3) for k, v in tonnes.most_common() if v > 0}, new_materials=len(new), materials=new,
                      dug=round(float(sum(tonnes[k] for k in dug)), 3), made=round(float(t.made.sum()), 3), made_end=mean("made", tail),
                      smelted=round(sum(m["tonnes"] for m in furnace), 4), smelted_kinds=len(furnace), metal=round(sum(m["tonnes"] for m in new if m["metal"]), 4),
                      hottest=max(y["hot"]), charge=round(sum(y["charge"]), 3), kw=mean("kw", tail), watts=mean("watts", tail), saved=mean("saved", tail),
                      kw_by={s: round(float(x), 4) for s, x in zip(SOURCES, share(t.kw)) if x > 0},
                      saved_by={s: round(float(x), 4) for s, x in zip(SOURCES, share(t.saved)) if x > 0},
                      what=dict(hands=round(float(t.task.sum() / max(t.weeks, 1)), 4), task={e: round(float(x), 4) for e, x in zip(EFFECTS, share(t.task)) if x > 0},
                                power={s: round(float(x), 4) for s, x in zip(SOURCES, share(t.saved)) if x > 0},
                                stuff={s: round(float(x) / sum(built_of.values()), 4) for s, x in built_of.most_common()}),
                      effect={e: round(float(x), 3) for e, x in zip(EFFECTS, t.effect) if x > 0}, designs_used=len(used), designs_now=len(now),
                      kinds=len({(u["does"], u["by"]) for u in used if u["saved"] > 0}), kinds_now=len({(u["does"], u["by"]) for u in now if u["saved"] > 0}),
                      work={k: round(v, 3) for k, v in work.most_common() if v > 0}, machines=used[:25], built=round(t.sum["built"]), built_t=round(t.sum["built_t"], 2),
                      trade=round(sum(y["trade"]), 2), trade_each=mean("trade_each", tail), routes=mean("routes", tail)),
        jobs={j: round(float(x), 4) for j, x in zip(JOBS, share(t.jobs))},
        events=ev, weeks_with_too_much_news=t.sum["full_weeks"], yearly={k: v for k, v in y.items()},
        speed=dict(ms=round(float(np.median(t.ms)), 2) if t.ms else None, cpu_ms=round(float(np.median(t.cpu_ms)), 2) if t.cpu_ms else None))


# ------------------------------------------------------------------------------------------------------------- variety

def distance(a, b):
    """How different two planets' ways of living are, 0..1: the share that would have to be something else, averaged over
    goods other than food, the work machines do (by task and power) and what grown people spend their weeks on. Rocks
    differ by planet, so goods are compared by plain kind (stone, ore, cord...), not by name."""
    goods = lambda r: {k: v for k, v in r["industry"]["tonnes"].items() if k not in ("grain", "meat")}
    parts = [(goods(a), goods(b)), (a["industry"]["work"], b["industry"]["work"]), (a["jobs"], b["jobs"])]
    out = []
    for x, y in parts:
        if not x or not y:
            out.append(float(bool(x) != bool(y)))
            continue
        sx, sy = sum(x.values()), sum(y.values())
        out.append(.5 * sum(abs(x.get(k, 0) / sx - y.get(k, 0) / sy) for k in sorted({*x, *y})))
    return dict(all=sum(out) / 3, goods=out[0], machines=out[1], jobs=out[2])


def apart(x, y):
    """Share of `x` that would have to be something else to make it `y`, both {name: amount}."""
    sx, sy = sum(x.values()), sum(y.values())
    return .5 * sum(abs(x.get(k, 0) / sx - y.get(k, 0) / sy) for k in {*x, *y})


HANDS_MIN = 1.           # people whose work a planet's machines do, on average, from which on it has an industry to speak of


def industry(runs):
    """How far apart two planets' industries are in WHAT machines do, not how much: the share of machine work that would
    have to be another task, come from another source of power, or be done by machines of another main material. `within`: the
    same planets with other dice. Only planets whose machines do the work of HANDS_MIN people or more; the rest are `without`."""
    what = lambda r: _dig(r, ("industry", "what")) or {}
    has = [r for r in runs if what(r).get("hands", 0) >= HANDS_MIN]
    first, twin = [r for r in has if r["luck"] == 0], {r["seed"]: r for r in has if r["luck"] == 1}

    def far(a, b):
        d = {k: apart(what(a)[k], what(b)[k]) for k in ("task", "power", "stuff")}
        return dict(all=sum(d.values()) / 3, **d)
    m = lambda xs: {k: round(float(np.mean([x[k] for x in xs])), 4) for k in xs[0]} if xs else None
    both = [r for r in first if r["seed"] in twin]
    each = {str(r["seed"]): {k: round(v, 4) for k, v in far(r, twin[r["seed"]]).items()} for r in both}
    between = [far(a, b) for i, a in enumerate(first) for b in first[i + 1:]]
    # like with like: planets that were run twice, each run against each run of another planet
    fair = [far(a, b) for i, r in enumerate(both) for q in both[i + 1:] for a in (r, twin[r["seed"]]) for b in (q, twin[q["seed"]])]
    return dict(between=m(between), pairs=len(between), within=m([far(r, twin[r["seed"]]) for r in both]), twins=len(both), between_twins=m(fair),
                each=each, without=sum(1 for r in runs if what(r)) - len(has))


def variety(runs):
    first = [r for r in runs if r["luck"] == 0]
    twin = {r["seed"]: r for r in runs if r["luck"] == 1}
    between = [distance(a, b) for i, a in enumerate(first) for b in first[i + 1:]]
    within = [distance(r, twin[r["seed"]]) for r in first if r["seed"] in twin]
    m = lambda xs: {k: round(float(np.mean([x[k] for x in xs])), 4) for k in xs[0]} if xs else None
    return dict(between=m(between), pairs=len(between), within=m(within), twins=len(within),
                each={str(r["seed"]): round(distance(r, twin[r["seed"]])["all"], 4) for r in first if r["seed"] in twin})


# ------------------------------------------------------------------------------------------------------------- running

def fingerprint():
    """Of the simulation's source. Work saved under one version is never mixed with another."""
    h = hashlib.sha256(f"{jax.__version__} {MEASURES}".encode())
    src = Path(world.__file__).resolve().parents[1]
    for f in sorted([*src.rglob("*.py"), *src.rglob("*.np[yz]")]):
        if f.relative_to(src).parts[0] not in ("web", "server", "watcher", "god", "history"):
            h.update(str(f.relative_to(src)).encode() + f.read_bytes())
    return h.hexdigest()[:12]


def save(path, w, t):
    path.parent.mkdir(parents=True, exist_ok=True)
    store.save_tree(path, w, tally=base64.b64encode(pickle.dumps(t)).decode())


def load(path):
    try:
        w, meta = store.load_tree(path)
    except (FileNotFoundError, KeyError, OSError, ValueError):
        return None
    return w, pickle.loads(base64.b64decode(meta["tally"]))        # our own file, written a moment ago by `save`


class Stop:
    """Set by Ctrl-C, by being told to end, or by running out of minutes."""

    def __init__(self, minutes):
        self.at, self.asked = time.time() + 60 * minutes, False
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: setattr(self, "asked", True))

    def __bool__(self):
        return self.asked or time.time() > self.at


def run_one(f, cfg, seed, luck, years, path, stop, save_years=10, say=print):
    """-> the measures of one planet, or None if told to stop first."""
    got, end = load(path), round(years * YEAR)
    if got:
        w, t = got
        say(f"seed {seed}{' other dice' if luck else ''}: taking up again in year {t.weeks // YEAR}")
    else:
        from kindling.history.observe import own
        w, t = own(world.create(cfg, seed)), Tally()
        t.start(w)
    started, k = time.time(), 0
    while t.weeks < end:
        t0, c0 = time.perf_counter(), time.process_time()
        w, notes = f(w, jnp.int32(luck))
        notes = jax.device_get(notes)
        if k:                                        # the first round may include compiling
            t.ms.append((time.perf_counter() - t0) * 1000 / SEASON)
            t.cpu_ms.append((time.process_time() - c0) * 1000 / SEASON)
        k += 1
        for i in range(SEASON):
            pop = t.week({n: x[i] for n, x in notes.items()})
        if pop == 0 and t.weeks % YEAR == 0:
            for n, v in t.year.items():              # nobody left: the rest of the story is empty
                v += [0 if n == "people" else None if n in ("fed", "warm", "in_old", "change", "change_dead", "alone", "watts", "saved", "trade_each") else 0.] * (round(years) - len(v))
            t.weeks = end
            save(path, w, t)
            break
        if stop or t.weeks % (save_years * YEAR) == 0 or t.weeks >= end:
            save(path, w, t)
        if stop and t.weeks < end:
            return None
    say(f"seed {seed}{' other dice' if luck else ''}: {t.year['people'][-1]} people after {years:g} years ({time.time() - started:.0f} s)")
    return result(t, w, years)


def run(a):
    cfg = K.TIERS[a.tier]
    stop, fp = Stop(a.minutes), fingerprint()
    out = a.out or ROOT / "runs/score" / f"{a.tier}-{'-'.join(map(str, a.seeds))}-{a.years:g}y.json"
    work = (a.work or out.parent / "work") / f"{fp}-{a.tier}"
    f, runs, done = compile_watch(cfg), [], True
    # first every planet once, then the reruns with other dice, so that a run cut short is still useful
    for seed, luck in [(s, 0) for s in a.seeds] + [(s, 1) for s in a.seeds[:a.twins]]:
        kept = work / f"{seed}-{luck}-{a.years:g}y.json"
        r = store.read_json(kept)
        if r is None:
            if stop:
                done = False
                break
            r = run_one(f, cfg, seed, luck, a.years, work / f"{seed}-{luck}.npz", stop, a.save_years, lambda s: print(s, flush=True))
            if r is None:
                done = False
                break
            r = dict(seed=seed, luck=luck, **r)
            r["speed"]["peak_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
            kept.parent.mkdir(parents=True, exist_ok=True)
            store.write_atomic(kept, store.dumps(r))
        runs.append(r)
    if runs:
        card = dict(version=1, tier=a.tier, years=a.years, source=fp, complete=done, runs=runs, variety=variety(runs), industry=industry(runs))
        out.parent.mkdir(parents=True, exist_ok=True)
        store.write_atomic(out, store.dumps(card))
        table(card)
        print(f"\nsaved in {out}")
    if not done:
        print("\nNOT FINISHED. Saved; the same command carries on from here.")
        sys.exit(3)


# --------------------------------------------------------------------------------------------------- an old recording

def from_recording(path):
    """What seasonal frames can tell. Frames hold every town but at most 256 people, so whatever needs all the people, or
    every week, is left out rather than guessed. Reasons for a town's end come from the people the frames do show."""
    from kindling.history import Recording
    r = Recording(path)
    m, per, n = r.manifest, r.manifest["steps_per_frame"], len(r)
    end = r.step(n - 1)
    rows = collections.defaultdict(list)
    use = collections.defaultdict(lambda: [0, 0., 0])                 # design -> frames, copies, last step
    prev, where, tallies = {}, {}, collections.Counter()
    ends = collections.defaultdict(list)
    for u, s in r.sites.items():
        if s["ended_step"] is not None:
            ends[u] = s["ended_step"]
    why = {}
    for i in range(n):
        f, step = r.frame(i), r.step(i)
        uid, pop, root = f.site("uid").astype(int), f.site("pop"), f.site("root_uid").astype(int)
        N = max(pop.sum(), 1)
        now = set(uid.tolist())
        cast = dict(zip(f.person("uid").astype(int).tolist(), f.person("site_uid").astype(int).tolist()))
        for u in set(prev) - now:
            fate = collections.Counter()
            for p in [p for p, s in where.items() if s == u]:
                t = cast.get(p)
                c = r.cast.get(p, {})
                if t is None:
                    fate["died" if c.get("died_step") is not None and c["died_step"] <= step else "out of sight"] += 1
                else:
                    fate["joined another town" if t in prev else "moved away to a new place"] += 1
            why[u] = fate.most_common(1)[0][0] if fate else "nobody seen"
        born = np.array([r.sites[u]["founded_step"] for u in uid.tolist()])
        rows["people"].append(float(pop.sum()))
        rows["towns"].append(len(uid))
        for k in ("fed", "warm"):
            rows[k].append(float((pop * f.site(k)).sum() / N))
        rows["in_old"].append(float(pop[step - born >= 20 * YEAR].sum() / N) if len(uid) else None)
        rows["kw"].append(float(f.site("power").sum()))
        rows["trade"].append(float(sum(f.site(f"t{k}").sum() for k in range(K.LINKS))))
        by = collections.Counter()
        for q, p in zip(root.tolist(), pop.tolist()):
            by[q] += p
        rows["biggest"].append(max((v for k, v in by.items() if k >= 0), default=0) / N)
        for k in range(K.MACHINE_SLOTS):
            for d, c in zip(f.site(f"d{k}").astype(int).tolist(), f.site(f"n{k}").tolist()):
                if d >= 0 and c > 0:
                    v = use[d]
                    v[0], v[1], v[2] = v[0] + 1, v[1] + c, step
        prev, where = now, cast
    tail = lambda k, y=10: float(np.mean([x for x in rows[k][-4 * y:] if x is not None]))
    ev = collections.Counter(e["kind"] for e in r.events)
    life = lambda xs: [(((x["ended_step"] if x["ended_step"] is not None else end) - x["founded_step"]) / YEAR, x["ended_step"] is not None) for x in xs]
    py = sum(rows["people"]) * per / YEAR
    rate = lambda k: round(1000 * ev[k] / py, 3)
    towns = life(r.sites.values())
    new = [dict(slot=x["slot"], text=x["text"], by=PROCESSES[x["src"][2]], year=round(x["found_step"] / YEAR, 1)) for x in m["mats"] if x["src"][0] >= 0]
    late = [d for d, v in use.items() if v[2] >= end - YEAR]
    years = rows["people"][::4]
    old = [x for x in rows["in_old"][80:] if x is not None]
    run = dict(
        seed=m["seed"], luck=0,
        people=dict(headcount=years, end=rows["people"][-1], extinct=rows["people"][-1] == 0, person_years=round(py, 1), fed=float(np.mean(rows["fed"])), warm=float(np.mean(rows["warm"]))),
        towns=dict(life=survival(towns), apart={k: _split(dict(towns=dict(each=[dict(born=x["founded_step"], end=x["ended_step"]) for x in r.sites.values()]), people=dict(headcount=years)), k)
                                                for k in ("camps", "camps_share", "towns", "median", "5", "20")}, standing=sum(not e for _, e in towns), in_old_end=rows["in_old"][-1], in_old=float(np.mean(old)) if old else None,
                   ended_under_3=float(np.mean([a < 3 for a, e in towns if e])) if any(e for _, e in towns) else None, why=dict(collections.Counter(why.values()).most_common())),
        hierarchy=dict(life=survival(life(r.peoples.values())), biggest=tail("biggest"), raids=ev["raid"], conquests=ev["conquest"], splits=ev["split"], merges=ev["merge"],
                       raids_per_1000=rate("raid"), conquests_per_1000=rate("conquest"), splits_per_1000=rate("split"), merges_per_1000=rate("merge")),
        industry=dict(new_materials=len(new), materials=new, kw=tail("kw"), watts=1000 * float(np.mean(rows["kw"][-40:])) / max(tail("people"), 1),
                      designs_used=len(use), designs_now=len(late), trade_each=52 * tail("trade") / max(tail("people"), 1),
                      machines=[dict(id=d, text=r.designs[d]["text"], copies=round(v[1] / v[0], 2)) for d, v in sorted(use.items(), key=lambda z: -z[1][1])[:6] if d in r.designs]),
        speed={}, events=dict(ev))
    return dict(version=1, tier=f"recording {path}", years=round((end - m["step0"]) / YEAR, 2), complete=True, recording=True, runs=[run])


# ------------------------------------------------------------------------------------------------------------- showing

_at = lambda *ks: lambda r: _dig(r, ks)


def _dig(r, ks):
    for k in ks:
        r = r.get(k) if isinstance(r, dict) else None
    return r


pct = lambda x: f"{100 * x:.0f}%"
num = lambda x: f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"
# heading or (name, where to find it, how to write it, which way is up for the reader: 0 none)
LINES = [
    "PEOPLE",
    ("people at the end", _at("people", "end"), num),
    ("died out (1 = yes)", lambda r: float(r["people"]["extinct"]), num),
    ("years with anyone alive", lambda r: float(sum(x > 0 for x in r["people"]["headcount"])) if "headcount" in r["people"] else None, num),
    ("fed, share of need", _at("people", "fed"), pct),
    ("warm, share of need", _at("people", "warm"), pct),
    ("fed in the worst year", _at("people", "fed_worst_year"), pct),
    ("deaths a year per 1000", _at("people", "deaths_per_1000"), num),
    ("  of hunger and cold", _at("people", "deaths_from_want"), num),
    "PLACES, camps and towns together",
    ("places ever", _at("towns", "life", "count"), num),
    ("standing at the end", _at("towns", "standing"), num),
    ("half are gone after, years", _at("towns", "life", "median"), num),
    ("still there after 5 years", _at("towns", "life", "at", "5"), pct),
    ("still there after 20 years", _at("towns", "life", "at", "20"), pct),
    ("years lived of the first 20", _at("towns", "life", "mean_first_20"), num),
    ("ended ones that lasted under 3 years", _at("towns", "ended_under_3"), pct),
    ("ended ones short of food in last year", _at("towns", "hungry_before_end"), pct),
    ("people in towns over 20 years old, end", _at("towns", "in_old_end"), pct),
    ("  average after year 20", _at("towns", "in_old"), pct),
    "CAMPS AND TOWNS APART: a camp is a place in its first year",
    ("camps given up within the year", lambda r: _split(r, "camps"), num),
    ("  share of all places made", lambda r: _split(r, "camps_share"), pct),
    ("towns ever (stood a year)", lambda r: _split(r, "towns"), num),
    ("towns: half are gone after, years", lambda r: _split(r, "median"), num),
    ("towns: still there after 5 years", lambda r: _split(r, "5"), pct),
    ("towns: still there after 20 years", lambda r: _split(r, "20"), pct),
    "WHO FOLLOWS WHOM",
    ("new leader, times a year per adult", _at("hierarchy", "change"), num),
    ("  because the old one died", _at("hierarchy", "change_by_death"), num),
    ("adults who follow nobody", _at("hierarchy", "alone"), pct),
    ("peoples of 12 or more, ever", _at("hierarchy", "life", "count"), num),
    ("half are gone after, years", _at("hierarchy", "life", "median"), num),
    ("years lived of the first 20", _at("hierarchy", "life", "mean_first_20"), num),
    ("biggest people, share of all*", _at("hierarchy", "biggest"), pct),
    ("levels in the deepest tree*", _at("hierarchy", "deepest"), num),
    ("average level*", _at("hierarchy", "depth"), num),
    ("raids per 1000 person-years", _at("hierarchy", "raids_per_1000"), num),
    ("conquests", _at("hierarchy", "conquests_per_1000"), num),
    ("splits", _at("hierarchy", "splits_per_1000"), num),
    ("merges", _at("hierarchy", "merges_per_1000"), num),
    "INDUSTRY",
    ("tonnes dug", _at("industry", "dug"), num),
    ("tonnes worked into something new", _at("industry", "made"), num),
    ("  only possible in a furnace", _at("industry", "smelted"), num),
    ("  metal", _at("industry", "metal"), num),
    ("new materials", _at("industry", "new_materials"), num),
    ("hottest furnace, C (0 = open fires, 700)", _at("industry", "hottest"), num),
    ("machine power, W a person*", _at("industry", "watts"), num),
    ("work machines do, hands per 100 adults*", lambda r: None if _dig(r, ("industry", "saved")) is None else 100 * r["industry"]["saved"], num),
    ("different machines ever used", _at("industry", "designs_used"), num),
    ("  in the last year", _at("industry", "designs_now"), num),
    ("kinds (task and power) ever", _at("industry", "kinds"), num),
    *[(f"  machine work by {s}", (lambda s: lambda r: None if _dig(r, ("industry", "saved_by")) is None else r["industry"]["saved_by"].get(s, 0.))(s), pct) for s in SOURCES],
    *[(f"  machine work spent {n}", (lambda e: lambda r: None if not _dig(r, ("industry", "what")) else r["industry"]["what"]["task"].get(e, 0.))(e), pct)
      for e, n in dict(crush="crushing", cut="cutting", lift="raising water", warm="warming", smelt="melting", haul="pulling", press="pressing", spin="spinning").items()],
    ("goods carried, t a year per person*", _at("industry", "trade_each"), num),
    "SPEED",
    ("ms a week", _at("speed", "ms"), num),
    ("ms a week of processor time", _at("speed", "cpu_ms"), num),
    ("peak memory, GB", _at("speed", "peak_gb"), num),
]


def _lives(r, years=None):
    """[(years a place has lasted, ended?)] of one planet; [] when the card does not list its places."""
    end = (years or len(_dig(r, ("people", "headcount")) or [])) * YEAR
    return [((min(x["end"] if x["end"] is not None else end, end) - x["born"]) / YEAR, x["end"] is not None) for x in _dig(r, ("towns", "each")) or []]


def _split(r, what):
    """Camps and towns apart, worked out from the list of places, so that old cards can be read the same way. A town's life
    is counted from its founding, but only of places that stood a whole year: the curve starts there."""
    if _dig(r, ("towns", "each")) is None:
        return _dig(r, ("towns", "apart", what))
    lives = _lives(r)
    camps, towns = sum(e and a < 1 for a, e in lives), [(a, e) for a, e in lives if a >= 1]
    if what in ("camps", "towns"):
        return float(camps if what == "camps" else len(towns))
    if what == "camps_share":
        sure = camps + len(towns)                         # those in their first year at the end are neither yet
        return camps / sure if sure else None
    s = survival(towns)
    return s["median"] if what == "median" else s["at"].get(what)


def _cells(xs, how):
    return "".join(f"{'-' if x is None else how(x):>9}" for x in xs)


def _join(d, n=6):
    d = {k: v for k, v in d.items() if v}
    total = sum(d.values()) or 1
    return ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in sorted(d.items(), key=lambda z: -z[1])[:n]) or "none"


def _sum(runs, *ks):
    c = collections.Counter()
    for r in runs:
        c.update(_dig(r, ks) or {})
    return c


def table(card):
    runs = [r for r in card["runs"] if r["luck"] == 0]
    if card["complete"] is False:
        print("NOT FINISHED: only the planets below are done.")
    print(f"{card['tier']}, {card['years']:g} years.  * = last ten years.  '-' = not known, or for 'half are gone': more than half still stand")
    if card.get("recording"):
        print("From a recording: seasonal pictures only, so much is not known. Here a people may be of any size, and is counted as the recorder did.")
    print(f"{'planet':<42}" + "".join(f"{r['seed']:>9}" for r in runs) + (f"{'mean':>10}{'spread':>9}" if len(runs) > 1 else ""))
    for l in LINES:
        if isinstance(l, str):
            print(l)
            continue
        name, get, how = l
        xs = [get(r) for r in runs]
        if all(x is None for x in xs):
            continue
        ok = [x for x in xs if x is not None]
        print(f"  {name:<40}" + _cells(xs, how) + (f"{how(np.mean(ok)):>10}{how(np.std(ok, ddof=1)) if len(ok) > 1 else '-':>9}" if len(runs) > 1 and len(ok) == len(xs) else ""))
    if len(runs) > 1:
        # one curve for all planets together
        pooled = lambda k: [((x["end"] if x["end"] is not None else card["years"] * YEAR) / YEAR - x["born"] / YEAR, x["end"] is not None) for r in runs for x in r["towns"].get("each", [])]
        s = survival(pooled("towns"))
        if s["count"]:
            print(f"all places together: {s['count']}, still there after " + ", ".join(f"{y} years {pct(v)}" for y, v in s["at"].items() if v is not None)
                  + (f"; half gone after {s['median']:.1f} years" if s["median"] is not None else ""))
        s = survival([x for r in runs for x in _lives(r, card["years"]) if x[0] >= 1])
        if s["count"]:
            print(f"those that stood a year: {s['count']}, still there after " + ", ".join(f"{y} years {pct(v)}" for y, v in s["at"].items() if v is not None)
                  + (f"; half gone after {s['median']:.1f} years" if s["median"] is not None else ""))
    print("deaths:            ", _join(_sum(runs, "people", "deaths"), 8))
    print("why towns end:     ", _join(_sum(runs, "towns", "why"), 8))
    print("why peoples end:   ", _join(_sum(runs, "hierarchy", "why")))
    print("goods, by weight:  ", _join(_sum(runs, "industry", "tonnes"), 12))
    print("machine work:      ", _join(_sum(runs, "industry", "work"), 8))
    for r in runs:
        w = _dig(r, ("industry", "what"))
        if w and w["hands"]:
            print(f"industry of planet {r['seed']}: the work of {num(w['hands'])} people. By task: {_join(w['task'], 4)}. By power: {_join(w['power'], 3)}. Machines mostly of: {_join(w['stuff'], 3)}")
    print("what adults do:    ", _join(_sum(runs, "jobs"), 10))
    for r in runs:
        m = r["industry"].get("machines", [])
        if m and m[0].get("text"):
            print(f"planet {r['seed']}, most useful machine: {m[0]['text']}")
    for r in runs:
        for x in r["industry"]["materials"]:
            if x.get("needs_furnace") or x.get("metal"):
                print(f"planet {r['seed']}, from the furnace in year {x['year']}: {x['text']}, {x['tonnes']} t")
    v = card.get("variety")
    if v and v["between"]:
        print(f"variety, 0 to 1:    two planets differ by {v['between']['all']:.2f} (goods {v['between']['goods']:.2f}, machines {v['between']['machines']:.2f}, jobs {v['between']['jobs']:.2f}; {v['pairs']} pairs)")
    if v and v["within"]:
        print(f"                    one planet, other dice: {v['within']['all']:.2f} (goods {v['within']['goods']:.2f}, machines {v['within']['machines']:.2f}, jobs {v['within']['jobs']:.2f}; {v['twins']} planets)")
    _apart(card.get("industry"))


def _apart(v, name=""):
    say = lambda d: f"{d['all']:.2f} (task {d['task']:.2f}, power {d['power']:.2f}, material {d['stuff']:.2f})"
    if v and v["between"]:
        print(f"what industry is{name}, 0 to 1: two planets differ by {say(v['between'])}, {v['pairs']} pairs" + (f"; {v['without']} runs with hardly any machine work left out" if v["without"] else ""))
        if v["within"]:
            print(f"    one planet, other dice: {say(v['within'])}, {v['twins']} planets" + (f"; those same planets against each other: {say(v['between_twins'])}" if v["between_twins"] else ""))


_T = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086]


def _student(df):
    """Student's t for a 95% range; from 21 on a formula good to three digits."""
    return _T[df - 1] if df <= len(_T) else 1.96 + 2.37 / df + 2.9 / df ** 2


def compare(a, b):
    """Paired by planet and dice. The range is where the true average difference would lie 19 times in 20, if planets
    are fair draws; with few planets it is wide, as it should be."""
    if (a["tier"], a["years"]) != (b["tier"], b["years"]):
        print(f"WARNING: not the same kind of run: {a['tier']} {a['years']:g} years against {b['tier']} {b['years']:g} years")
    pick = lambda c: {(r["seed"], r["luck"]): r for r in c["runs"]}
    x, y = pick(a), pick(b)
    keys = sorted({*x} & {*y})
    seeds = sorted({s for s, _ in keys})
    if not seeds:
        sys.exit("no planets in common")
    dice = [k for k in keys if k[1] == 0]
    print(f"{len(seeds)} planets in common: {' '.join(map(str, seeds))}" + (f"; {len(keys) - len(dice)} of them run twice and averaged first" if len(keys) > len(dice) else ""))
    print(f"{'':<42}{'first':>9}{'second':>9}{'change':>9}   likely range of change   planets up/down")
    out, clear, asked = [], 0, 0
    for l in LINES:
        if isinstance(l, str):
            print(l)
            continue
        name, get, how = l
        pairs = []
        for s in seeds:
            va, vb = ([get(c[k]) for k in keys if k[0] == s] for c in (x, y))
            both = [(p, q) for p, q in zip(va, vb) if p is not None and q is not None]
            if both:
                pairs.append(np.mean(both, 0))
        if not pairs:
            continue
        p = np.array(pairs, float)
        d = p[:, 1] - p[:, 0]
        n, mean = len(d), d.mean()
        half = _student(n - 1) * d.std(ddof=1) / math.sqrt(n) if n > 1 else None
        sure = half is not None and abs(mean) > half and d.std() > 0
        asked, clear = asked + 1, clear + sure
        rng = "one planet only" if half is None else f"{how(mean - half)} to {how(mean + half)}"
        missing = f"  ({len(seeds) - n} planets without a number left out)" * (n < len(seeds))
        print(f"  {name:<40}{how(p[:, 0].mean()):>9}{how(p[:, 1].mean()):>9}{how(mean):>9}   {rng:<24} {int((d > 0).sum())}/{int((d < 0).sum())}{'  *' if sure else ''}{missing}")
        out.append(dict(name=name, first=p[:, 0].mean(), second=p[:, 1].mean(), change=mean, half=half, up=int((d > 0).sum()), down=int((d < 0).sum()), clear=bool(sure)))
    print(f"* = the range leaves out zero. {clear} of {asked} measures; about {asked * .05:.0f} would by chance alone if nothing had changed.")
    for c, n in ((a, "first"), (b, "second")):
        v = c.get("variety")
        if v and v["between"]:
            print(f"variety {n}: two planets {v['between']['all']:.2f}, same planet with other dice {v['within']['all'] if v['within'] else float('nan'):.2f}")
        _apart(c.get("industry"), f", {n}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--tier", default="test", choices=list(K.TIERS))
    p.add_argument("--years", type=int, default=80)
    p.add_argument("--twins", type=int, default=0, help="also run the first N planets with other dice")
    p.add_argument("--out", type=Path)
    p.add_argument("--work", type=Path, help="where unfinished work is kept (default: work/ beside --out)")
    p.add_argument("--minutes", type=float, default=14)
    p.add_argument("--save-years", type=int, default=10)
    p.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    p.add_argument("--recording", type=Path)
    p.add_argument("--show", type=Path)
    a = p.parse_args()
    read = lambda f: store.read_json(f) or sys.exit(f"no scorecard in {f}")
    if a.compare:
        compare(*map(read, a.compare))
    elif a.show:
        table(read(a.show))
    elif a.recording:
        card = from_recording(a.recording)
        table(card)
        if a.out:
            store.write_atomic(a.out, store.dumps(card))
    elif a.seeds:
        run(a)
    else:
        p.error("give --seeds, --recording, --show or --compare")


if __name__ == "__main__":
    main()
