"""What the recorder sees, computed on the device beside the simulation.

`Eye` is the recorder's own memory carried along with the world (never read by the world). `Engine` compiles two
functions: `advance` runs up to a season and collects events, inventors and new designs step by step; `snap` turns the
world into one recorded frame. Live runs, replays and branches all call the same compiled `advance`, because XLA may
round differently when the same step is compiled inside a different loop.
"""
import dataclasses
import functools
import math
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K
from ..core.det import segcount, segsum
from ..core.grid import make_grid
from ..core.names import EV, PROBES
from ..core.struct import struct
from ..nature.air import finer
from ..nature.water import WEEK_S, gather_rivers
from .ways import WAYS, ways

SEASON = K.STEPS_PER_SEASON
CAST = 256                 # people per frame
CAST_HEADS = 192           # of which at most this many because they lead, so inventors still fit on big planets
NEW_DESIGNS = 8            # blueprints copied out per step; a larger burst drains over the next steps
DEATHS = 1024              # recorded people whose deaths are reported per frame
HUES = 24

#        name        lo     hi    log
FIELDS = [("temp", -80., 80., False),        # C
          ("snow", .5, 5000., True),         # mm water
          ("ice", 0., 1., False),
          ("moist", 0., 1., False),
          ("forest", 0., 1., False),
          ("farm", 0., 1., False),
          ("dirt", 0., 1., False),
          ("ash", 0., 1., False),
          ("road", 0., 1., False),
          ("people", 1e-3, 1e3, True),       # per km2
          ("folk", 0., 1., False),           # ring hue; keeps its last value where nobody lives any more
          ("power", 1e-2, 1e5, True),        # kW
          ("flowgoods", 1e-2, 1e4, True)]    # t/week
SITE_FIELDS = ["uid", "cell", "pop", "folk", "root_uid", "head_uid", "fed", "warm", "power",
               *[f"{k}{i}" for i in range(K.MACHINE_SLOTS) for k in "dn"], *[f"{k}{i}" for i in range(K.LINKS) for k in "lt"], *WAYS]
PERSON_FIELDS = ["uid", "cell", "site_uid", "job", "health", "leader_uid", "rank", "folk", "age_years", "fame"]
RIVER_LO, RIVER_HI = .1, 1e4   # m3/s at byte 1 and 255

_A_PERSON = [EV[k] for k in ("leader_rises", "leader_dies", "split", "merge", "raid", "conquest")]
_B_PERSON = [EV[k] for k in ("invention", "first_of_kind", "knowhow_lost", "split", "merge", "raid", "conquest")]
_A_DESIGN = [EV[k] for k in ("invention", "first_of_kind", "machine_built", "machine_burst", "machine_worn_out",
                             "knowhow_lost")]
_GOD_PERSON = ("strike", "inspire", "move")      # god actions whose god_act carries a person uid in b
_NEWBORN = [EV["invention"], EV["first_of_kind"]]


@functools.lru_cache(maxsize=1)
def _god_person():
    try:
        from ..god.spec import KINDS
        return [KINDS.index(k) for k in _GOD_PERSON]
    except ImportError:
        return [-1]


@struct
class Eye:
    tracked: jnp.ndarray     # [Q] uid of the recorded person living in this row, -1
    died: jnp.ndarray        # [Q] step they died, -1
    spot: jnp.ndarray        # [Q] recent part in events; fades
    gen: jnp.ndarray         # [D] how many earlier designs this library slot has held; -1 unused so far
    was: jnp.ndarray         # [D] slot in use after the last step
    stamp: jnp.ndarray       # [D,3] step, maker uid, site: tells a new design from the old one in the same slot
    parent_id: jnp.ndarray   # [D,2] lasting design ids
    fresh: jnp.ndarray       # [D] not copied out yet
    land_ref: jnp.ndarray    # [C] m, height in the last land file
    river_ref: jnp.ndarray   # [C] uint8, rivers in the last land file
    down_ref: jnp.ndarray    # [C] drainage in the last land file
    runoff: jnp.ndarray      # [C] m3/s that rises here in a mean year. Rivers are drawn from this, not from this year's rain
    hue: jnp.ndarray         # [C] last folk seen here

    @classmethod
    def from_old(cls, have):
        """An eye from a checkpoint made before rivers were steady; `settle` gives it what it lacks."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{**dict.fromkeys(names), **{k: v for k, v in have.items() if k in names}})


def new_eye(w, cfg):
    Q, D, C = cfg.max_people, cfg.max_designs, cfg.n_cells
    n = lambda *s: jnp.full(s, -1, jnp.int32)
    return Eye(n(Q), n(Q), jnp.zeros(Q), n(D), jnp.zeros(D, bool), n(D, 3), n(D, 2), jnp.zeros(D, bool),
               jnp.asarray(w.land.height) + 0., jnp.zeros(C, jnp.uint8), jnp.asarray(w.land.down) + 0, rises(w), jnp.zeros(C))


def settle(w, eye):
    """Complete an old eye: its rivers stay the size they were last drawn."""
    if eye.runoff is not None:
        return eye
    b = eye.river_ref.astype(jnp.float32)
    flow = jnp.where(b > 0, RIVER_LO * (RIVER_HI / RIVER_LO) ** ((b - 1) / 254), 0)
    return eye.replace(runoff=rises(w, flow), down_ref=jnp.asarray(w.land.down) + 0)


def _isin(x, vals):
    return (x[..., None] == jnp.asarray(vals, jnp.int32)).any(-1)


def _river(flow, height):
    b = jnp.log(jnp.maximum(flow, 1e-6) / RIVER_LO) / np.log(RIVER_HI / RIVER_LO) * 254 + 1
    return jnp.where((flow < RIVER_LO) | (height < 0), 0, jnp.clip(jnp.round(b), 1, 255)).astype(jnp.uint8)


def _side(C):
    return round((C / 6) ** .5)


def rises(w, flow=None):
    """m3/s that rises in each cell when its rivers carry `flow` (as they do now), or 300 mm a year where none have run yet."""
    h, C = w.land.height, w.land.height.shape[0]
    flow, land = jnp.nan_to_num(w.water.flow if flow is None else flow, posinf=0., neginf=0.), h > 0
    came = segsum(jnp.where(land & (w.land.down != jnp.arange(C)), jnp.clip(flow, 0, 1e5), 0), w.land.down, C)
    flat = jnp.asarray(make_grid(_side(C)).area) * 1e6 * .3 / 31557600.
    return jnp.where(flow.max() > 0, _under_sea(jnp.clip(flow - came, 0, 1e5), land), flat)


def _under_sea(runoff, land):
    """Seabed gets the runoff of the nearest land, in case it is ever raised."""
    nbr, known, x = make_grid(_side(land.shape[0])).nbr, land, jnp.where(land, runoff, 0)
    mean = x.sum() / jnp.maximum(land.sum(), 1)
    for _ in range(8):
        n = known[nbr].sum(1)
        x = jnp.where(known, x, (x[nbr] * known[nbr]).sum(1) / jnp.maximum(n, 1))
        known = known | (n > 0)
    return jnp.where(known, x, mean)


def bed(w, runoff):
    """[C] uint8 river size when `runoff` follows the drainage of the land as it is now."""
    h, C = w.land.height, w.land.height.shape[0]
    return _river(gather_rivers(jnp.clip(runoff, 0, 1e4), w.land.down, h > 0, _side(C)), h)


COARSE, AHEAD, CLOSE = 48, 20, 7       # cells along a face; ordinary years at least; of them on the finer of two maps
LITTLE = .5                             # mm a week: where both maps saw less than this, their ratio says nothing


def _years_ahead(w, cfg, m, spans):
    """Mean weekly runoff [6*m*m] of the coming years on a map of m cells a face, without people, for each of `spans` (weeks, rising)."""
    from ..core.state import empty_world
    from ..nature import _climate
    n = cfg.n_face
    k = n // m
    small = dataclasses.replace(cfg, n_face=m, max_sites=1, max_people=1, max_designs=1)
    h, land = w.land.height, w.land.height > 0
    tot = lambda x: x.reshape(6, m, k, m, k).sum((2, 4)).reshape(-1)
    n_land = tot(land.astype(jnp.float32))
    dry = 2 * n_land >= k * k
    mean = lambda x: jnp.where(dry, tot(jnp.where(land, x, 0.)) / jnp.maximum(n_land, 1), tot(jnp.where(land, 0., x)) / jnp.maximum(k * k - n_land, 1))
    s, me = empty_world(small, w.key), jnp.arange(6 * m * m, dtype=jnp.int32)
    part = lambda a, b, names: a.replace(**{f: mean(getattr(b, f)) for f in names})
    s = s.replace(causes=w.causes, land=part(s.land, w.land, ("height", "soil")).replace(down=me), life=part(s.life, w.life, ("forest", "farm")),
                  sky=part(s.sky, w.sky, ("temp", "rain", "snow", "ice", "wind", "uv", "ash")),
                  water=part(s.water, w.water, ("moist",)))

    def week(i, c):
        s, x = _climate(c[0], small, (w.step + i).astype(jnp.float32), rivers=False)
        return s, c[1] + x["runoff"]
    c, at, out = (s, jnp.zeros(6 * m * m)), 0, []
    for end in spans:
        c = jax.lax.fori_loop(at, end, week, c)
        at = end
        out.append(_under_sea(c[1] / end, dry))
    return out


def climate_runoff(w, cfg):
    """`runoff` of the coming years, found by running the planet's own weather ahead without people. A river's bed is made by
    many years, and any one year may bring half or twice as much. Large planets are watched on a coarser map.
    The map has to be fine, or mountains catch too little rain, but the same wet and dry spells pass over any map. So a map of
    half the width sees all the years and says by how much the first few, seen on the finer map too, were unusual."""
    n, C = cfg.n_face, cfg.n_cells
    m = max(d for d in range(1, min(n, COARSE) + 1) if n % d == 0)
    year = K.STEPS_PER_YEAR * jnp.maximum(w.causes.year_scale, .05)                       # of this planet: whole ones, so that no season counts twice
    whole = lambda years: (jnp.ceil(years * K.STEPS_PER_YEAR / year) * year).astype(jnp.int32)
    if m % 2 or m < 24:
        mm, = _years_ahead(w, cfg, m, [whole(AHEAD)])
    else:
        mm, = _years_ahead(w, cfg, m, [whole(CLOSE)])
        few, all_ = _years_ahead(w, cfg, m // 2, [whole(CLOSE), whole(AHEAD)])
        mm = jnp.maximum((mm + LITTLE) * jnp.clip(finer((all_ + LITTLE) / (few + LITTLE), m), .25, 4) - LITTLE, 0)
    mm = jnp.broadcast_to(mm.reshape(6, m, 1, m, 1), (6, m, n // m, m, n // m)).reshape(C)
    return jnp.nan_to_num(mm) * jnp.asarray(make_grid(n).area) * 1e3 / WEEK_S


def _library(w, eye):
    """Notice newly admitted designs. A lasting design id is slot + max_designs * gen: slots get reused."""
    lib = w.lib
    D = lib.alive.shape[0]
    stamp = jnp.stack([lib.step, lib.maker_uid, lib.site], 1)
    new = lib.alive & (~eye.was | (stamp != eye.stamp).any(1))
    gen = eye.gen + new
    slot = jnp.arange(D)
    old_id = jnp.where(eye.was, eye.gen * D + slot, -1)       # names of the slots before this step
    new_id = jnp.where(gen >= 0, gen * D + slot, -1)
    p = lib.parent
    ok = (p >= 0) & (p < D)
    q = jnp.where(ok, p, 0)
    pid = jnp.where(ok, jnp.where(old_id[q] >= 0, old_id[q], new_id[q]), -1)
    pid = jnp.where(new[:, None], pid, eye.parent_id)
    eye = eye.replace(gen=gen, was=lib.alive, stamp=jnp.where(new[:, None], stamp, eye.stamp), parent_id=pid,
                      fresh=(eye.fresh | new) & lib.alive)
    return eye, old_id, new_id


def _find(ppl, uid):
    """Row holding each uid (dead or alive), -1 if none."""
    hit = (ppl.uid[None] == uid[:, None]) & (uid[:, None] >= 0)
    return jnp.where(hit.any(1), jnp.argmax(hit, 1), -1)


def _who(old, new, uid):
    """Facts about people by uid. The world before the step is asked first: the dead may have lost their row since."""
    def facts(w, r):
        p, q = w.ppl, jnp.clip(r, 0)
        s = p.site[q]
        su = jnp.where(s >= 0, w.sites.uid[jnp.clip(s, 0)], -1)
        i = jnp.stack([p.uid[q], p.born[q], p.mum[q], su], 1)
        return jnp.where(r[:, None] >= 0, i, -1), jnp.concatenate([p.folk[q][:, None], p.temper[q]], 1)
    r0, r1 = _find(old.ppl, uid), _find(new.ppl, uid)
    (i0, f0), (i1, f1) = facts(old, r0), facts(new, r1)
    use1 = r1 >= 0
    live = use1 & new.ppl.alive[jnp.clip(r1, 0)]
    return {"i": jnp.where(use1[:, None], i1, i0), "f": jnp.where(use1[:, None], f1, f0), "live": live}, \
        jnp.where(live, r1, -1)


def observe(old, w, eye):
    """One step's worth of notes."""
    Q, D = eye.tracked.shape[0], eye.gen.shape[0]
    p, ev = w.ppl, w.ev
    gone = (eye.tracked >= 0) & (eye.died < 0) & (~p.alive | (p.uid != eye.tracked))
    eye = eye.replace(died=jnp.where(gone, w.step, eye.died))
    eye, old_id, new_id = _library(w, eye)

    # blueprints on their way out
    order = jnp.argsort(~eye.fresh, stable=True)[:NEW_DESIGNS]
    has = eye.fresh[order]
    lib = w.lib
    take = lambda x: x[order]
    s = lib.site[order]
    d = {"id": jnp.where(has, new_id[order], -1), "parent": eye.parent_id[order], "step": lib.step[order],
         "maker_uid": lib.maker_uid[order], "site_uid": jnp.where(s >= 0, w.sites.uid[jnp.clip(s, 0)], -1),
         "design": jax.tree.map(lambda x: x[order].astype(jnp.uint8), lib.design),
         "prof": jax.tree.map(take, lib.prof)}
    eye = eye.replace(fresh=eye.fresh.at[jnp.where(has, order, D)].set(False, mode="drop"))

    # events: which subjects are people, which are designs
    N = K.EVENTS_PER_STEP
    on = jnp.arange(N) < ev.n
    au = jnp.where(on & _isin(ev.kind, _A_PERSON), ev.a, -1)
    by_god = (ev.kind == EV["god_act"]) & _isin(ev.a, _god_person())
    bu = jnp.where(on & (_isin(ev.kind, _B_PERSON) | by_god), ev.b, -1)
    uids = jnp.concatenate([au, bu, jnp.where(has, lib.maker_uid[order], -1)])
    blank = jax.eval_shape(lambda: _who(old, w, uids))
    who, row = jax.lax.cond((uids >= 0).any(), lambda: _who(old, w, uids),
                            lambda: jax.tree.map(lambda x: jnp.full(x.shape, -1, x.dtype) if x.dtype != bool
                                                 else jnp.zeros(x.shape, bool), blank))
    slot = jnp.clip(ev.a, 0, D - 1)
    did = jnp.where(_isin(ev.kind, _NEWBORN) | (old_id[slot] < 0), new_id[slot], old_id[slot])
    a = jnp.where(_isin(ev.kind, _A_DESIGN) & (ev.a >= 0), did, ev.a)

    # remember them: they enter cast.json, so their deaths must be noted, and they earn a place in the next frames
    r = jnp.where(row >= 0, row, Q)
    free = eye.tracked[jnp.clip(r, 0, Q - 1)] < 0
    mag = jnp.concatenate([ev.mag, ev.mag, jnp.zeros(NEW_DESIGNS)])
    eye = eye.replace(tracked=eye.tracked.at[jnp.where(free, r, Q)].set(who["i"][:, 0], mode="drop"),
                      spot=jnp.where(p.uid == old.ppl.uid, eye.spot, 0.).at[r].max(1 + jnp.nan_to_num(mag), mode="drop"))
    return eye, {"step": w.step, "n": ev.n, "kind": ev.kind, "cell": ev.cell, "a": a, "b": ev.b, "mag": ev.mag,
                 "who": who, "new": d}


def quantise(x, lo, hi, log):
    x = jnp.nan_to_num(x, nan=0., posinf=hi, neginf=lo)
    if log:
        b = jnp.log(jnp.maximum(x, lo * .1) / lo) * (255 / np.log(hi / lo))
        return jnp.where(x < lo * .5, 0, jnp.clip(jnp.round(b), 1, 255)).astype(jnp.uint8)
    return jnp.clip(jnp.round((x - lo) * (255 / (hi - lo))), 0, 255).astype(jnp.uint8)


def _short(x, bits=9):
    """Round a float to `bits` mantissa bits (9: one part in 1000) so that rows compress."""
    x = jnp.clip(jnp.nan_to_num(x.astype(jnp.float32)), -1e30, 1e30)      # rounding up must not reach infinity
    drop = 23 - bits
    u = jax.lax.bitcast_convert_type(x, jnp.uint32)
    return jax.lax.bitcast_convert_type((u + (1 << (drop - 1))) & jnp.uint32(0xFFFFFFFF << drop & 0xFFFFFFFF), jnp.float32)


def _site_hue(w):
    """Hue of each site's largest lineage: the busiest arc of the ring, then the mean inside it."""
    p, S = w.ppl, w.sites.alive.shape[0]
    s = jnp.where(p.alive & (p.site >= 0), p.site, -1)
    b = jnp.clip((p.folk * HUES).astype(jnp.int32), 0, HUES - 1)
    n = segcount(jnp.where(s >= 0, s * HUES + b, -1), S * HUES).reshape(S, HUES)
    top = jnp.argmax(2 * n + jnp.roll(n, 1, 1) + jnp.roll(n, -1, 1), 1)
    mid = (top + .5) / HUES
    off = (p.folk - mid[jnp.clip(s, 0)] + .5) % 1. - .5
    near = jnp.where((s >= 0) & (jnp.abs(off) < 1.5 / HUES), s, -1)
    mean = segsum(off, near, S, 1e-4) / jnp.maximum(segcount(near, S), 1)
    return (mid + mean) % 1.


def _weather_weights(speed, wind, temp):
    """How much each workshop probe resembles the conditions. The economy's own mix, so that the power shown is the
    power that ran; nearest probes by distance where that package is missing."""
    try:
        from ..economy.blend import weights
        return weights(speed, wind, temp)
    except ImportError:
        gap = (jnp.stack([speed, wind, temp], -1)[:, None] - jnp.asarray(PROBES, jnp.float32)) / jnp.asarray([1., 5., 25.])
        wt = 1 / ((gap ** 2).sum(-1) + .03) ** 2
        return wt / wt.sum(1, keepdims=True)


def site_power(w):
    """kW turning at each site: tested power in this week's water, wind and cold, times how much of what the machines
    could do was really delivered (idle for want of crew, fuel or work counts as still)."""
    s, prof = w.sites, w.lib.prof
    c, d = jnp.clip(s.cell, 0), jnp.clip(s.machine, 0)
    wt = _weather_weights(w.water.speed[c], w.sky.wind[c], w.sky.temp[c])
    n = jnp.where((s.machine >= 0) & s.alive[:, None], s.count, 0.)
    could = jnp.einsum("sp,skpe->ske", wt, prof.effect[d])
    try:
        from ..economy.needs import melting
        could = melting(could, jnp.einsum("sp,skp->sk", wt, prof.temp[d]))          # a lukewarm hearth has no part in what was smelted
    except ImportError:
        pass
    could = could * n[..., None]
    done = jnp.where(could > 0, s.output[:, None] / jnp.maximum(could.sum(1, keepdims=True), 1e-9), 0.).max(-1)
    return (n * jnp.einsum("sp,skp->sk", wt, prof.power[d]) * jnp.clip(done, 0, 1)).sum(1) / 1e3


def _biggest(cell, size, C):
    """For every cell, the index of the row with the largest size there (-1 none), whatever the scatter order."""
    ok = cell >= 0
    seg = jnp.where(ok, cell, C)
    top = jax.ops.segment_max(jnp.where(ok, size, -jnp.inf), seg, C + 1)
    win = ok & (size == top[seg])
    return jnp.maximum(jax.ops.segment_max(jnp.where(win, jnp.arange(cell.shape[0]), -1), seg, C + 1)[:C], -1)


def digest(w):
    """32-bit fingerprint of every bit of the world, for checking that a replay really is exact."""
    total = jnp.uint32(0)
    for n, x in enumerate(jax.tree.leaves(w)):
        if jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
            x = jax.random.key_data(x)
        x = x.astype(jnp.uint32) if x.dtype == bool or x.dtype.itemsize < 4 else jax.lax.bitcast_convert_type(x, jnp.uint32)
        x = x.ravel()
        m = (jnp.arange(x.shape[0], dtype=jnp.uint32) + jnp.uint32(977 * n + 1)) * jnp.uint32(2654435761)
        x = (x ^ (x >> 15)) * (m | 1)
        total = (total ^ (x ^ (x >> 13)).sum(dtype=jnp.uint32)) * jnp.uint32(16777619) + jnp.uint32(n)
    return total


def snap(w, eye, area, living=None):
    """One frame. Rows of live sites and chosen people are packed to the front. living: `ways.ways` of this world; without it
    those columns say -1, not known."""
    s, p, lib = w.sites, w.ppl, w.lib
    S, Q, C, D = s.alive.shape[0], p.alive.shape[0], area.shape[0], lib.alive.shape[0]
    height = w.land.height

    # who is worth showing: heads of sites and of peoples, then fame, recent deeds and following, then familiar faces
    home = p.alive & (p.site >= 0)
    hr = jnp.where(s.alive & (s.head >= 0), s.head, Q)
    rr = jnp.where(hr < Q, p.root[jnp.clip(hr, 0, Q - 1)], Q)
    lead = jnp.zeros(Q + 1, bool).at[hr].set(True).at[jnp.where(rr >= 0, rr, Q)].set(True)[:Q] & home
    reach = p.rank.astype(jnp.float32)
    k, h = jax.lax.top_k(jnp.where(lead, 1 + reach, -1.), min(CAST_HEADS, Q))
    chosen = jnp.zeros(Q + 1, bool).at[jnp.where(k > 0, h, Q)].set(True)[:Q]
    fame = jnp.nan_to_num(jnp.maximum(p.fame, 0))
    # a face already in the recording has a small head start over a stranger, which keeps the cast from churning
    note = jnp.log1p(fame + eye.spot) + .3 * jnp.log1p(reach) + .1 * (eye.tracked == p.uid)
    k, row = jax.lax.top_k(jnp.where(~home, -1., jnp.where(chosen, 1e6 + reach, note)), min(CAST, Q))
    n_cast = (k >= 0).sum()
    show = k >= 0
    uid_of = lambda r: jnp.where((r >= 0) & p.alive[jnp.clip(r, 0)], p.uid[jnp.clip(r, 0)], -1)
    ps = jnp.clip(p.site[row], 0)
    f = lambda x: x.astype(jnp.float32)
    cast = jnp.stack([f(p.uid[row]), f(s.cell[ps]), f(s.uid[ps]), f(p.job[row]), jnp.round(p.health[row] * 128) / 128,
                      f(uid_of(p.leader[row])), f(p.rank[row]), _short(p.folk[row], 12),
                      _short((w.step - p.born[row]) / K.STEPS_PER_YEAR, 11), _short(p.fame[row])], 1)
    cast = jnp.where(show[:, None], jnp.nan_to_num(cast), 0)

    # deaths out, then start following today's faces
    dead = jnp.nonzero(eye.died >= 0, size=min(DEATHS, Q), fill_value=Q)[0]
    dq = jnp.clip(dead, 0, Q - 1)
    deaths = jnp.where((dead < Q)[:, None], jnp.stack([eye.tracked[dq], eye.died[dq]], 1), -1)
    tracked, died = eye.tracked.at[dead].set(-1, mode="drop"), eye.died.at[dead].set(-1, mode="drop")
    t = jnp.where(show & (tracked[row] < 0), row, Q)
    tracked = tracked.at[t].set(jnp.where(t < Q, p.uid[row], -1), mode="drop")

    # sites
    hue, power = _site_hue(w), site_power(w)
    ids = jnp.where(eye.gen >= 0, eye.gen * D + jnp.arange(D), -1)
    n = jnp.where(s.machine >= 0, s.count, 0.)
    held = (s.machine >= 0) & (n > 0)
    mach = jnp.where(held, ids[jnp.clip(s.machine, 0)], -1)
    live_link = (s.link >= 0) & s.alive[jnp.clip(s.link, 0)]
    link = jnp.where(live_link, s.uid[jnp.clip(s.link, 0)], -1)
    sent = jnp.where(live_link, s.traded, 0.)
    head_uid = jnp.where(hr < Q, uid_of(jnp.minimum(hr, Q - 1)), -1)
    root_uid = jnp.where(hr < Q, uid_of(jnp.where(rr < Q, rr, -1)), -1)
    pair = lambda a, b: jnp.stack([f(a), _short(b)], 2).reshape(S, -1)
    rows = jnp.concatenate([jnp.stack([f(s.uid), f(s.cell), f(s.pop), _short(hue, 12), f(root_uid), f(head_uid),
                                       _short(s.fed, 7), _short(s.warm, 7), _short(power)], 1),
                            pair(mach, n), pair(link, sent),
                            jnp.full((S, len(WAYS)), -1.) if living is None else _short(living)], 1)
    order = jnp.argsort(~s.alive, stable=True)
    n_sites = s.alive.sum()
    site_rows = jnp.where((jnp.arange(S) < n_sites)[:, None], jnp.nan_to_num(rows[order]), 0)

    # fields
    cell = jnp.where(s.alive & (s.cell >= 0), s.cell, -1)
    pop = jnp.where(s.alive, f(s.pop), 0.)
    ok = jnp.where(s.alive[:, None, None] & live_link[..., None], s.path, -1)
    along = jnp.where(ok >= 0, ok, -1).reshape(-1)
    load = jnp.broadcast_to(jnp.nan_to_num(sent)[..., None], s.path.shape).reshape(-1)
    goods = segsum(jnp.clip(load, 0, 1e4), along, C, 1e-2)
    folk_cell = _biggest(cell, pop, C)
    folk_road = _biggest(jnp.where(load > .01, along, -1), load, C)
    seen = jnp.where(folk_road >= 0, hue[jnp.clip(folk_road, 0) // (K.LINKS * K.LINK_PATH)], eye.hue)
    seen = jnp.where((folk_cell >= 0), hue[jnp.clip(folk_cell, 0)], seen)
    raw = {"temp": w.sky.temp, "snow": w.sky.snow, "ice": w.sky.ice, "moist": w.water.moist, "forest": w.life.forest,
           "farm": w.life.farm, "dirt": w.life.dirt, "ash": w.sky.ash, "road": w.road,
           "people": segsum(pop, cell, C, 1.) / area, "folk": seen,
           "power": segsum(jnp.clip(jnp.nan_to_num(power), 0, 1e6), cell, C, 1e-2), "flowgoods": goods}
    fields = jnp.stack([quantise(raw[name], lo, hi, log) for name, lo, hi, log in FIELDS])

    # ground: a new land file when its shape, a coast, or the way or size of a river has changed. Rivers are as wide as many
    # years make them, so weather alone never moves or resizes one.
    river, down = bed(w, eye.runoff), w.land.down
    moved = jnp.abs(height - eye.land_ref)
    write = ((moved.max() > 5.) | (moved.mean() > .5) | ((height > 0) != (eye.land_ref > 0)).any() | (down != eye.down_ref).any()
             | (jnp.abs(river.astype(jnp.int32) - eye.river_ref) > 4).any())
    river = jnp.where(write, river, eye.river_ref)
    way = make_grid(_side(C)).nbr == down[:, None]
    # 1/256 m, in two parts: the steps by which water finds its way over a plain are centimetres
    z = jnp.round(jnp.clip(jnp.nan_to_num(height), -32000, 32000) * 256).astype(jnp.int32)
    z = jnp.where(height > 0, jnp.maximum(z, 1), z)
    metres = (z + 128) >> 8                 # and what is over, -128..127, is the low byte of z

    bad = sum((~jnp.isfinite(x)).sum() for x in jax.tree.leaves((w.land, w.sky, w.water, w.life, s, p))
              if jnp.issubdtype(x.dtype, jnp.floating))
    eye = eye.replace(tracked=tracked, died=died, spot=eye.spot * .85, hue=seen,
                      land_ref=jnp.where(write, height, eye.land_ref), river_ref=river, down_ref=jnp.where(write, down, eye.down_ref))
    out = {"step": w.step, "fields": fields, "sites": site_rows, "n_sites": n_sites, "cast": cast, "n_cast": n_cast,
           "cast_i": jnp.stack([p.born[row], p.mum[row]], 1), "cast_f": p.temper[row], "deaths": deaths,
           "founded": s.founded[order],
           "land": write, "height": metres.astype(jnp.int16), "fine": (z & 255).astype(jnp.uint8),
           "down": jnp.where(way.any(1), jnp.argmax(way, 1), 255).astype(jnp.uint8),
           "plate": (w.land.plate & 255).astype(jnp.uint8), "river": river,
           "mats": {"alive": w.mats.alive, "props": w.mats.props, "src": w.mats.src, "found": w.mats.found},
           "sum": {"pop": jnp.where(s.alive, s.pop, 0).sum(), "sites": n_sites, "machines": jnp.where(s.alive[:, None], n, 0).sum(),
                   "power": jnp.where(s.alive, power, 0).sum(), "designs": lib.alive.sum()},
           "bad": bad, "digest": digest(w)}
    return eye, out


def own(tree):
    """Private strongly typed copies, so buffers can be donated without touching anyone else's arrays."""
    def f(x):
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
            return jax.random.wrap_key_data(jnp.array(jax.random.key_data(x), copy=True), impl=jax.random.key_impl(x))
        x = x if isinstance(x, jax.Array) else np.asarray(x)
        return jnp.array(x, dtype=x.dtype, copy=True)
    return jax.tree.map(f, tree)


class Engine:
    def __init__(self, step_fn, cfg):
        from ..economy import blend, market, needs, roles  # noqa: F401  `ways` uses them; their constants must not be made while tracing
        from ..lead import tree  # noqa: F401
        g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))
        self.step_fn, self.cfg, self.area = step_fn, cfg, g.area

        def advance(w, eye, n):
            shape = jax.eval_shape(lambda w, e: observe(w, w, e)[1], w, eye)
            notes = jax.tree.map(lambda x: jnp.zeros((SEASON, *x.shape), x.dtype), shape)

            def body(c):
                i, w, eye, notes = c
                w2 = jax.tree.map(lambda a, b: a if jnp.issubdtype(b.dtype, jax.dtypes.prng_key)
                                  else jnp.asarray(a, b.dtype), step_fn(w), w)
                eye, o = observe(w, w2, eye)
                return i + 1, w2, eye, jax.tree.map(lambda b, x: b.at[i].set(x), notes, o)
            _, w, eye, notes = jax.lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), w, eye, notes))
            return w, eye, notes
        self._advance = jax.jit(advance, donate_argnums=(0, 1))
        self._snap = jax.jit(lambda w, eye, area: snap(w, eye, area, ways(w, cfg, g)))
        self._first = jax.jit(lambda w, eye: observe(w, w, eye))
        self.digest = jax.jit(digest)
        self._runoff = jax.jit(functools.partial(climate_runoff, cfg=cfg))
        self._bed = jax.jit(lambda w, eye: eye.replace(river_ref=bed(w, eye.runoff)))

    def advance(self, w, eye, n):
        """Run n <= 13 steps. Consumes w and eye."""
        assert 0 < n <= SEASON
        return self._advance(w, eye, jnp.int32(n))

    def snap(self, w, eye):
        return self._snap(w, eye, self.area)

    def rain(self, w, eye):
        """Work out what the rivers carry in the long run. Only for worlds that have weather, not for made-up ones."""
        return eye.replace(runoff=self._runoff(w))

    def first(self, w, eye):
        """The eye as it is when the first land file is written."""
        return self._bed(w, eye)

    def look(self, w, eye):
        """Notes on the world as it stands (the start, or just after a god action)."""
        return self._first(w, eye)


@functools.lru_cache(maxsize=4)
def engine(step_fn, cfg) -> Engine:
    return Engine(step_fn, cfg)
