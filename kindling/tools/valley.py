"""The valley experiment: one river valley, a hard winter, a few bands of people, some centuries. What do they build?

  python tools/valley.py run --stuff clay --seed 1 --years 300 --out runs/valley [--seconds 50]     stops when time is up; the same
                                                                                                   command carries on from there
  python tools/valley.py report --out runs/valley      result.json, and lineage.png: every kind of machine that was found
  python tools/valley.py run ... --seconds 1           compiles everything into the cache (about two minutes) and little else

People, their needs, economy and leaders are the real packages; only weather and ground are made up here, the same in every
run, so that runs differ by nothing but the minerals in the valley and the dice. All minerals come from one fixed table.
"""
import argparse
import json
import os
import pickle
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jax_cache"))
import jax
import jax.numpy as jnp
import numpy as np

from kindling import economy, invent, lead, people
from kindling.core import config as K, events
from kindling.core.config import Cfg
from kindling.core.det import segsum
from kindling.core.grid import make_grid
from kindling.core.names import EFFECTS, EV, J, PARTS
from kindling.core.state import Design, Profile, empty_world
from kindling.nature import life
from kindling.workshop import describe, testbed

CFG = Cfg(16, 1024, 12, 128, 64, 4)
G = make_grid(CFG.n_face)
STUFF = dict(                                        # what the ground holds besides granite and limestone
    wood=[], clay=["raw clay", "coal"], copper=["copper", "salt"], iron=["iron ore", "coal", "firestone"], glass=["obsidian", "sulphur", "tar"])
YEAR = 52


def start(stuff, seed):
    w = empty_world(CFG, jax.random.key(1000 + seed))
    c0 = 8 * 16 + 8                                  # middle of the first face
    km = np.arccos(np.clip(G.xyz @ G.xyz[c0], -1, 1)) * K.RADIUS_KM
    land = km < 60
    j = np.arange(CFG.n_cells) // 16 % 16
    river = land & (j == 8)
    height = np.where(land, np.where(river, 40., 60. + 250. * (np.abs(j - 8) > 1)), -2500.)
    down = np.where(river, G.nbr[:, 0], np.arange(CFG.n_cells))
    near = land & (np.abs(j - 8) == 1)
    down = np.where(near, np.where(j > 8, G.nbr[:, 3], G.nbr[:, 2]), down)
    ms = testbed.mats(raw_only=True)
    ore = np.zeros((CFG.n_cells, K.N_MINERAL), np.float32)
    rng = np.random.default_rng(5)                   # the same veins in every run
    for n in ["granite", "limestone"] + STUFF[stuff]:
        ore[:, testbed.SLOT[n] - K.N_LIVING] = land * rng.uniform(.5, 1.5, CFG.n_cells) * (2500 if n == "granite" else 900)
    f = lambda x: jnp.asarray(x, jnp.float32)
    w = w.replace(land=w.land.replace(height=f(height), down=jnp.asarray(down, jnp.int32), soil=f(land * .4), ore=f(ore)), mats=ms,
                  life=w.life.replace(forest=f(land * .45), game=f(land * .4)))
    w = weather(w, w.key)
    for m in (people, economy, lead, invent):
        w = jax.jit(lambda w, m=m: m.init(w, CFG, G))(w)
    return jax.jit(plain)(w)


def weather(w, key):
    """Summers of 21 C, winters of -15 C with the river frozen, windier in the cold half; good and bad years."""
    t = w.step / YEAR
    kw, ky = jax.random.fold_in(key, w.step), jax.random.fold_in(key, 10 ** 6 + w.step // YEAR)
    z = jax.random.normal(kw, (3,))
    year = jax.random.normal(ky, (2,))
    land = w.land.height > 0
    cold = jnp.cos(2 * jnp.pi * t)
    temp = 3 - 18 * cold + 1.5 * year[0] + 2.5 * z[0] - .0065 * jnp.maximum(w.land.height - 40, 0)
    ice = jnp.clip(-temp / 5, 0, 1)
    river = land & (w.land.height < 50)
    rain = jnp.maximum(14 + 5 * year[1] + 8 * z[1], 0)
    moist = jnp.clip(w.water.moist + (jnp.clip(.36 + .10 * cold + .05 * year[1], .05, .9) - w.water.moist) * .15 + .001 * rain, 0, 1)
    wind = jnp.clip(5.5 + 2.5 * cold + 2.5 * z[2] + .006 * jnp.maximum(w.land.height - 40, 0), .5, 16)
    speed = jnp.where(river, 1.9 - .5 * jnp.sin(2 * jnp.pi * t), .5) * (1 - ice) * land
    one = jnp.ones(CFG.n_cells)
    w = w.replace(sky=w.sky.replace(temp=temp * one, rain=rain * one, snow=jnp.where(temp < 0, 30., 0.) * one, ice=ice, wind=wind * one, uv=.05 * one,
                                    ash=w.sky.ash * .8),
                  water=w.water.replace(speed=speed, flow=jnp.where(river, 40., 1.5) * land * (1 - .8 * ice), moist=moist * land))
    lf, grid = w.life, G
    T, farmed = w.sky.temp, lf.farm
    suit = jnp.where(land, life.growing(T, w.water.moist), 0)
    area = jnp.asarray(grid.area)
    cell = jnp.where(w.sites.alive, w.sites.cell, -1)
    spread = lambda x: segsum(x, cell, CFG.n_cells) / area
    crop = life.crop(lf.crop, farmed, w.land.soil, jnp.clip((T - 3) / 13, 0, 1), w.water.moist, w.sky.uv, 0., 0. * one, T, lf.dirt)
    forest = life.forest(lf.forest, suit, T, w.water.moist, farmed, spread(life.wood_taken(w)), CFG.n_face)
    game = life.game(lf.game, forest, suit, T, w.sky.snow, w.water.moist, farmed, lf.dirt, spread(w.sites.labour[:, J["forage"]]), w.land.height, ice, CFG.n_face)
    return w.replace(life=lf.replace(crop=crop, forest=forest * land, game=game * land, dirt=lf.dirt * .985))


def plain(w):
    """No weakly typed numbers, so that nothing is compiled twice."""
    return jax.tree.map(lambda x: x if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else jnp.asarray(x, x.dtype), w)


def _season(w):
    def week(w, _):
        w0, w = w, weather(w.replace(ev=events.clear(w.ev)), w.key)
        for salt, m in enumerate((people, economy, lead, invent)):
            w = m.step(w, CFG, G, jax.random.fold_in(jax.random.fold_in(w.key, w.step), salt))
        w = jax.tree.map(lambda x, y: x if jnp.issubdtype(y.dtype, jax.dtypes.prng_key) else jnp.asarray(x, y.dtype), w.replace(step=w.step + 1), w0)
        return w, w.ev
    return jax.lax.scan(week, w, length=13)


season = jax.jit(_season)
_take = jax.jit(lambda w, d: jax.tree.map(lambda x: x[d], (w.lib.design, w.lib.prof, w.lib.parent, w.lib.maker_uid, w.lib.site, w.lib.step)))


_glance = jax.jit(lambda w: dict(pop=w.ppl.alive.sum(), sites=w.sites.alive.sum(), fed=w.sites.fed, warm=w.sites.warm, alive=w.sites.alive, npop=w.sites.pop,
                                 machine=w.sites.machine, count=w.sites.count, kw=economy.activity(w, CFG, G)[1], know=w.lib.knowers, lib=w.lib.alive,
                                 want=w.sites.want, inv=w.sites.labour[:, J["invent"]], mats=w.mats.alive))


def run(stuff, seed, years, out, seconds):
    path = Path(out) / f"{stuff}_{seed}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        w, log = pickle.loads(path.read_bytes())
        w = jax.tree.map(jnp.asarray, w)
        w = w.replace(key=jax.random.wrap_key_data(w.key))
    else:
        w, log = start(stuff, seed), dict(designs=[], slot={}, events=[], years=[], stuff=stuff, seed=seed)
    t0 = time.time()
    while int(w.step) < years * YEAR and time.time() - t0 < seconds:
        w, evs = season(w)
        evs = jax.device_get(evs)
        for e in (jax.tree.map(lambda x: x[t], evs) for t in range(13)):
            for i in range(int(e.n)):
                k, a = int(e.kind[i]), int(e.a[i])
                if k in (EV["invention"], EV["first_of_kind"]):
                    d, p, par, uid, site, st = jax.device_get(_take(w, a))
                    log["slot"][a] = len(log["designs"])
                    log["designs"].append(dict(id=len(log["designs"]), step=int(st), first=k == EV["first_of_kind"], maker=int(uid), site=int(w.sites.uid[site]),
                                               parent=[log["slot"].get(int(x), -1) for x in par], design=[np.asarray(x, np.int16) for x in (d.part, d.orient, d.mat)],
                                               prof=p, mag=float(e.mag[i]), built=0., most=0., use=0))
                if k in (EV["knowhow_lost"], EV["machine_built"], EV["machine_burst"], EV["machine_worn_out"], EV["new_material"], EV["famine"], EV["cold_deaths"], EV["epidemic"]):
                    log["events"].append((int(w.step), k, a if k not in (EV["knowhow_lost"], EV["machine_built"], EV["machine_burst"], EV["machine_worn_out"]) else log["slot"].get(a, -1), float(e.mag[i])))
        x = jax.device_get(_glance(w))
        on = x["alive"]
        for d in np.unique(x["machine"][on]):
            if d >= 0 and int(d) in log["slot"]:
                r, m = log["designs"][log["slot"][int(d)]], x["machine"][on] == d
                r["use"] += 1
                r["most"], r["built"] = max(r["most"], float(x["count"][on][m].sum())), r["built"] + float(x["kw"][on][m].sum()) / 4        # kW-years
        if int(w.step) % YEAR == 0:
            pop = np.maximum(x["npop"][on], 1)
            log["years"].append(dict(year=int(w.step) // YEAR, pop=int(x["pop"]), sites=int(x["sites"]), fed=float((x["fed"][on] * pop).sum() / pop.sum()),
                                     warm=float((x["warm"][on] * pop).sum() / pop.sum()), machines=float(x["count"][on][x["machine"][on] >= 0].sum()), kw=float(x["kw"][on].sum()),
                                     library=int(x["lib"].sum()), known=int((x["know"][x["lib"]] > 0).sum()), inventing=float(x["inv"][on].sum()),
                                     want=[round(float(v), 2) for v in x["want"][on].mean(0)], stuffs=int(x["mats"].sum())))
            if int(w.step) // YEAR % 10 == 0:
                y = log["years"][-1]
                print(f"{stuff}/{seed} year {y['year']:3d}: {y['pop']:4d} people {y['sites']} sites, fed {y['fed']:.2f} warm {y['warm']:.2f}, {y['machines']:.0f} machines {y['kw']:.2f} kW, "
                      f"library {y['library']}, inventors {y['inventing']:.1f}, {y['stuffs']} stuffs, want {y['want']}, {len(log['designs'])} so far ({time.time() - t0:.0f}s)", flush=True)
            if int(x["pop"]) == 0:
                print("everybody is dead")
                break
    log["report"] = invent.report(w)
    log["mats"] = jax.device_get(w.mats)
    path.write_bytes(pickle.dumps((jax.device_get(w.replace(key=jax.random.key_data(w.key))), log)))
    print(json.dumps(log["report"]))
    return int(w.step) >= years * YEAR


_bench = jax.jit(jax.vmap(lambda p, o, m, ms, c: __import__("kindling.workshop", fromlist=["evaluate"]).evaluate(Design(p, o, m), ms, c), (0, 0, 0, None, None)))


def essential(r, mats, causes):
    """[120] bool: blocks without which the machine does less than nine tenths of its best work, tried one at a time."""
    part, ori, mat = (np.asarray(x, np.int32) for x in r["design"])
    full = np.flatnonzero(part.reshape(-1))
    test = np.repeat(part.reshape(1, -1), K.N_BLOCKS, 0)
    test[np.arange(len(full)), full] = 0
    same = lambda x: jnp.broadcast_to(x, (K.N_BLOCKS, *K.DESIGN_SHAPE))
    p = _bench(jnp.asarray(test.reshape(-1, *K.DESIGN_SHAPE)), same(ori), same(mat), mats, causes)
    probe, e = r["main"]
    v = np.asarray(p.effect)[:, probe, e] * np.asarray(p.ok)
    need = np.zeros(K.N_BLOCKS, bool)
    need[full[v[:len(full)] < .9 * r["prof"].effect[probe, e]]] = True
    return need


def facts(r, mats):
    """What a design is, from its measurements."""
    p, d = r["prof"], Design(*(np.asarray(x, np.int32) for x in r["design"]))
    k = int(invent.kind_of(jax.tree.map(jnp.asarray, p), bool((d.part == PARTS.index("handle")).any())))
    e = k // 8
    return dict(r, kind=invent.kind_text(k), kind_id=k, main=(int(np.argmax(p.effect[:, e])), e), n=int((d.part > 0).sum()), name=invent.name_design(d, p),
                text=describe(d, p, mats))


def load(path):
    w, log = pickle.loads(Path(path).read_bytes())
    log["designs"] = [facts(r, log["mats"]) for r in log["designs"]]
    log["causes"] = w.causes
    return log


def draw(items, mats, path, cols=5, size=400):
    from draw_machine import sheet
    pics = [(Design(*(np.asarray(x) for x in r["design"])), t, r["prof"].omega) for r, t in items]
    sheet(pics, mats, cols=cols, size=size).save(path)


def caption(r, extra=""):
    return f"year {r['step'] // YEAR + 1}  no {r['id']}  {r['name']}\n" + "\n".join(textwrap.wrap(extra + r["text"], 58)[:6])


def report(out):
    logs = {p.stem: load(p) for p in sorted(Path(out).glob("*.pkl"))}
    raise SystemExit(f"{len(logs)} runs")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["run", "report"])
    a.add_argument("--stuff", default="clay", choices=list(STUFF))
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--years", type=int, default=300)
    a.add_argument("--seconds", type=float, default=1e9)
    a.add_argument("--out", default="runs/valley")
    n = a.parse_args()
    if n.what == "run":
        run(n.stuff, n.seed, n.years, n.out, n.seconds)
    else:
        report(n.out)
