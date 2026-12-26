"""The valley experiment: one river valley, a hard winter, a few bands of people, some centuries. What do they build?

  python tools/valley.py run --stuff clay --seed 1 --years 300 --out runs/valley [--seconds 50]     stops when time is up; the same
                                                                                                   command carries on from there
  python tools/valley.py run --stuff all --seed 1 2    all minerals and these seeds, the run that is furthest behind first
  python tools/valley.py report --out runs/valley      result.json, and lineage.png: one line of descent from every run
  python tools/valley.py run ... --seconds 1           compiles everything into the cache (about two minutes) and little else
  python tools/valley.py run ... --without hunch       the same valley where every change is blind; or --without powers: the yard keeps
                                                       one contraption a kind of work, not one for each source of power
  python tools/valley.py hunch --seed 20 21 22         does the learned proposer beat blind changes? Same seeds, same places
  python tools/valley.py audit --out runs/valley       does any machine that evolved give out more than it takes in?
  python tools/valley.py forget --out runs/valley      everybody in a finished run forgets its commonest machine: what becomes of it?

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
from kindling.core.names import E, EV, J, PART, PARTS, PROBES
from kindling.core.state import Design, empty_world
from kindling.nature import life
from kindling.economy import machines, needs
from kindling.invent import yard
from kindling.workshop import describe, evaluate, testbed
from kindling.workshop.physics import _lanes, measure

CFG = Cfg(16, 1024, 12, 128, 64, 4)
G = make_grid(CFG.n_face)
STUFF = dict(                                        # what the ground holds besides granite and limestone
    wood=[], clay=["raw clay", "coal"], copper=["copper", "salt"], iron=["iron ore", "coal", "firestone"], glass=["obsidian", "sulphur", "tar"])
YEAR = 52


def start(stuff, seed):
    w = empty_world(CFG, jax.random.key(1000 + seed))
    c0 = 8 * 16 + 8                                  # middle of the first face
    km = np.arccos(np.clip(G.xyz @ G.xyz[c0], -1, 1)) * K.RADIUS_KM
    land = km < 30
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
    w = w.replace(land=w.land.replace(height=f(height), down=jnp.asarray(down, jnp.int32), soil=f(land * .3), ore=f(ore)), mats=ms,
                  life=w.life.replace(forest=f(land * .4), game=f(land * .3)))
    w = weather(w, w.key)
    for m in (people, economy, lead, invent):
        w = jax.jit(lambda w, m=m: m.init(w, CFG, G))(w)
    return jax.jit(plain)(w)


def weather(w, key):
    """Summers of 21 C, winters of -17 C with the river frozen, windier in the cold half; good and bad years."""
    t = w.step / YEAR
    kw, ky = jax.random.fold_in(key, w.step), jax.random.fold_in(key, 10 ** 6 + w.step // YEAR)
    z = jax.random.normal(kw, (3,))
    year = jax.random.normal(ky, (2,))
    land = w.land.height > 0
    cold = jnp.cos(2 * jnp.pi * t)
    temp = 2 - 19 * cold + 1.5 * year[0] + 2.5 * z[0] - .0065 * jnp.maximum(w.land.height - 40, 0)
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
                                 want=w.sites.want, inv=w.sites.labour[:, J["invent"]], mats=w.mats.alive, reach=_reach(w), eased=_eased(w)))


def _eased(w):
    """[S] worker-weeks a week that the machines standing here take off people's hands just now, less those who mind them."""
    n = needs.look(w, CFG, jax.tree.map(jnp.asarray, G))
    out, hot, _, _, _, crew = machines.run(w, n)
    use = (jnp.minimum(out, n.load) * needs.UNIT).at[:, E["smelt"]].multiply(hot > needs.OPEN_FIRE)
    return (use.sum(1) - .6 * crew) * w.sites.alive


def _reach(w):
    """[8] of the work people would like off their hands, the share that one copy of the best machine understood at each place
    would save it, net of crew, fuel and upkeep. A measure of the art itself, whatever has been built so far."""
    m, on = w.learn.invent, w.sites.alive[:, None]
    have = m["have"].reshape(-1, yard.N_CH, 4)[:, :K.N_EFFECTS].max(-1)
    return (jnp.minimum(have, m["need"]) * on).sum(0) / jnp.maximum((m["need"] * on).sum(0), 1e-6)


OF_DESIGN = [EV[k] for k in ("knowhow_lost", "machine_built", "machine_burst", "machine_worn_out")]
TOLD = [EV[k] for k in ("new_material", "famine", "cold_deaths", "epidemic")]


def without(what):
    """Switches one thing off, before anything is compiled."""
    if what == "powers":
        f = yard.niches
        yard.niches = lambda src, heat: f(src * 0, heat)


def run(stuff, seed, years, out, seconds, less=None):
    path = Path(out) / f"{stuff}_{seed}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        w, log = pickle.loads(path.read_bytes())
        w = jax.tree.map(jnp.asarray, w)
        w = w.replace(key=jax.random.wrap_key_data(w.key))
    else:
        w, log = start(stuff, seed), dict(designs=[], slot={}, events=[], years=[], stuff=stuff, seed=seed)
        if less == "hunch":
            w = w.replace(learn=w.learn.replace(invent={**w.learn.invent, "trust": jnp.float32(0.)}))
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
                if k in OF_DESIGN or k in TOLD:
                    log["events"].append((int(w.step), k, log["slot"].get(a, -1) if k in OF_DESIGN else a, float(e.mag[i])))
        x = jax.device_get(_glance(w))
        on = x["alive"]
        log["ease"] = log.get("ease", 0.) + float(x["eased"][on].sum()) / 4
        heads = x["npop"][on]
        log["worst"] = [min(a, float((b[on] * heads).sum() / max(heads.sum(), 1))) for a, b in zip(log.get("worst", [1., 1.]), (x["fed"], x["warm"]))]
        for d in np.unique(x["machine"][on]):
            if d >= 0 and int(d) in log["slot"]:
                r, m = log["designs"][log["slot"][int(d)]], x["machine"][on] == d
                r["use"] += 1
                r["most"], r["built"] = max(r["most"], float(x["count"][on][m].sum())), r["built"] + float(x["kw"][on][m].sum()) / 4        # kW-years
        if int(w.step) % YEAR == 0:
            pop = np.maximum(x["npop"][on], 1)
            log["years"].append(dict(year=int(w.step) // YEAR, pop=int(x["pop"]), sites=int(x["sites"]), fed=float((x["fed"][on] * pop).sum() / pop.sum()),
                                     warm=float((x["warm"][on] * pop).sum() / pop.sum()), machines=float(x["count"][on][x["machine"][on] >= 0].sum()), kw=float(x["kw"][on].sum()),
                                     worst=log.pop("worst"), eased=log.pop("ease") / max(int(x["pop"]), 1), library=int(x["lib"].sum()), known=int((x["know"][x["lib"]] > 0).sum()), inventing=float(x["inv"][on].sum()), reach=[round(float(v), 3) for v in x["reach"]],
                                     want=[round(float(v), 2) for v in x["want"][on].mean(0)], stuffs=int(x["mats"].sum())))
            if int(w.step) // YEAR % 10 == 0:
                y = log["years"][-1]
                print(f"{stuff}/{seed} year {y['year']:3d}: {y['pop']:4d} people {y['sites']} sites, fed {y['fed']:.2f} warm {y['warm']:.2f} (worst {y['worst'][0]:.2f} {y['worst'][1]:.2f}), {y['machines']:.0f} machines {y['kw']:.2f} kW, "
                      f"library {y['library']}, inventors {y['inventing']:.1f}, {y['stuffs']} stuffs, reach {np.mean(y['reach']):.3f}, eased {y['eased']:.3f}, {len(log['designs'])} so far ({time.time() - t0:.0f}s)", flush=True)
            if int(x["pop"]) == 0:
                print("everybody is dead")
                break
    log["report"] = invent.report(w)
    log["mats"] = jax.device_get(w.mats)
    path.write_bytes(pickle.dumps((jax.device_get(w.replace(key=jax.random.key_data(w.key))), log)))
    path.with_suffix(".txt").write_text(str(int(w.step) // YEAR if bool(w.ppl.alive.any()) else 9999))     # nobody left, nothing more to run
    print(stuff, seed, "year", int(w.step) // YEAR, json.dumps(log["report"]), flush=True)


_bench = jax.jit(jax.vmap(lambda p, o, m, ms, c: evaluate(Design(p, o, m), ms, c), (0, 0, 0, None, None)))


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


def caption(r, extra=""):
    return f"year {r['step'] // YEAR + 1}  no {r['id']}  {r['name']}\n" + "\n".join(textwrap.wrap(extra + r["text"], 58)[:6])


def ancestry(designs, i, most=6):
    """The line of descent that ends in design i, through the parent that did most of the same work; oldest first."""
    line, seen = [i], {i}
    while len(line) < most:
        r = designs[line[-1]]
        ps = [p for p in r["parent"] if p >= 0 and p not in seen]
        if not ps:
            break
        line.append(max(ps, key=lambda p: (designs[p]["kind_id"] // 8 == r["kind_id"] // 8, p)))
        seen.add(line[-1])
    return line[::-1]


def ladder(L, step=50):
    """Fifty years at a time: new blueprints, new kinds, those that came to stand for two years, how far
    the art reached (_reach), and the share of everybody's time that machines really gave back (_eased)."""
    n, seen, rows = L["years"][-1]["year"], set(), []
    for a in range(0, n, step):
        ds = [r for r in L["designs"] if a <= r["step"] // YEAR < a + step]
        kinds = {r["kind"] for r in ds}
        ys = L["years"][a:a + step]
        rows.append(dict(years=f"{a + 1}-{min(a + step, n)}", inventions=len(ds), new_kinds=len(kinds - seen), stood=sum(r["use"] >= 8 for r in ds),
                         reach=round(float(np.mean(ys[-1]["reach"])), 3) if "reach" in ys[-1] else None, eased=round(float(np.mean([y["eased"] for y in ys])), 3), kw=round(float(np.mean([y["kw"] for y in ys])), 1),
                         stuffs=ys[-1]["stuffs"], blocks=round(float(np.mean([r["n"] for r in ds] or [0])), 1)))
        seen |= kinds
    return rows


def apart(a, b):
    """0 the same kinds of machine in use, 1 none in common."""
    return 1 - len(a & b) / max(len(a | b), 1)


def report(out):
    out = Path(out)
    logs = {p.stem: load(p) for p in sorted(out.glob("*_*.pkl"))}
    runs, used = {}, {}
    for name, L in logs.items():
        ds = L["designs"]
        for r in ds:
            r["needed"] = essential(r, L["mats"], L["causes"])
            r["essential"] = int(r["needed"].sum())
        useful = [r for r in ds if r["use"] >= 8]                                         # stood and was seen in at least eight seasons
        used[name] = {r["kind"].replace(" with a second job", "") for r in useful}
        kinds = {}
        for r in ds:
            kinds.setdefault(r["kind"], r["step"] // YEAR + 1)
        runs[name] = dict(stuff=L["stuff"], seed=L["seed"], ground=["granite", "limestone"] + STUFF[L["stuff"]], years=L["years"][-1]["year"], tallies=L["report"],
                          first_year_of_kind=kinds, kinds_in_use=sorted(used[name]), hungriest_season=min(y["worst"][0] for y in L["years"]),
                          coldest_season=min(y["worst"][1] for y in L["years"]), curve=L["years"][9::10], ladder=ladder(L),
                          lost=[dict(year=s // YEAR + 1, design=d) for s, k, d, m in L["events"] if k == EV["knowhow_lost"]],
                          designs=[dict(id=r["id"], year=r["step"] // YEAR + 1, kind=r["kind"], name=r["name"], text=r["text"], parent=r["parent"], maker_uid=r["maker"], blocks=r["n"],
                                        blocks_that_matter=r["essential"], seasons_in_use=r["use"], most_copies=r["most"], kw_years=round(r["built"], 1),
                                        design=[np.asarray(x).reshape(-1).tolist() for x in r["design"]]) for r in ds])
    # do runs with the same minerals end up with more alike machines than runs with different ones?
    names = list(runs)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[:i]]
    gap = {p: apart(used[p[0]], used[p[1]]) for p in pairs}
    lab = [runs[n]["stuff"] for n in names]
    # the same question asked of what the machines are made of: tonnes of each stuff in the machines that stood, by seasons
    made_of = {n: sum(r["use"] * r["prof"].mass / max(r["prof"].mass.sum(), 1e-9) for r in L["designs"]) for n, L in logs.items()}
    made_of = {n: v / max(v.sum(), 1e-9) for n, v in made_of.items()}
    # and of which parts are in them
    parts = {n: {PARTS[p] for r in L["designs"] if r["use"] >= 8 for p in np.unique(r["design"][0].reshape(-1)[r["needed"]])} for n, L in logs.items()}
    measures = dict(kinds=gap, parts={p: apart(parts[p[0]], parts[p[1]]) for p in pairs}, stuffs={p: float(np.abs(made_of[p[0]] - made_of[p[1]]).sum() / 2) for p in pairs})

    def contrast(lab, gap):
        of = dict(zip(names, lab))
        same, diff = [gap[p] for p in pairs if of[p[0]] == of[p[1]]], [gap[p] for p in pairs if of[p[0]] != of[p[1]]]
        return (np.mean(diff) - np.mean(same), np.mean(same), np.mean(diff)) if same and diff else (0., float("nan"), float("nan"))
    alike = {}
    for what, gap in measures.items():
        rng = np.random.default_rng(0)
        d, same, diff = contrast(lab, gap)
        chance = np.mean([contrast(list(rng.permutation(lab)), gap)[0] >= d - 1e-12 for _ in range(4000)])
        alike[what] = dict(same_minerals=round(float(same), 3), different_minerals=round(float(diff), 3), chance_of_so_big_a_gap=round(float(chance), 4))
    share = {k: sum(k in used[n] for n in names) for k in sorted(set().union(*used.values()))}
    odd = sorted(({"run": n, "id": r["id"], "year": r["step"] // YEAR + 1, "kind": r["kind"], "runs_with_kind": share.get(r["kind"].replace(" with a second job", ""), 0),
                   "blocks_that_matter": r["essential"], "seasons_in_use": r["use"], "text": r["text"]}
                  for n, L in logs.items() for r in L["designs"] if r["use"] >= 8), key=lambda x: -x["blocks_that_matter"] / (1 + x["runs_with_kind"]))[:20]
    res = dict(runs=runs, kinds_in_use=share, apart=alike, least_expected=odd)
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for n, r in runs.items():
        t = r["tallies"]
        print(f"{n:10s} {r['years']} years: {t['inventions']} inventions, {len(r['kinds_in_use'])} kinds in use, hungriest {r['hungriest_season']:.2f} coldest {r['coldest_season']:.2f}, "
              f"lost {t['lost']}, learned by trade {t['by_trade']} by study {t['by_study']}\n           {', '.join(r['kinds_in_use'])}")
        for x in r["ladder"]:
            print("          ", "  ".join(f"{k} {v}" for k, v in x.items()))
    print("runs in which each kind was in use:", share)
    print(json.dumps(res["apart"]))
    for x in odd[:10]:
        print(x["run"], x["id"], "year", x["year"], x["kind"], f"{x['blocks_that_matter']} blocks matter, {x['seasons_in_use']} seasons,", x["text"][:300])
    # one line of descent a run: the one ending in the least expected machine that was really used
    items, cols = [], 5
    for n, L in logs.items():
        ds = L["designs"]
        real = [r for r in ds if r["use"] >= 8]
        if not real:
            continue
        end = max(real, key=lambda r: (len(ancestry(ds, r["id"], cols)) >= 3, r["essential"] / (1 + share.get(r["kind"].replace(" with a second job", ""), 0))))
        line = ancestry(ds, end["id"], cols)
        items += [(ds[i], caption(ds[i], f"[{n}] {ds[i]['essential']} of {ds[i]['n']} blocks matter, {ds[i]['use'] / 4:.0f} years in use. "), L["mats"]) for i in line]
        items += [None] * (cols - len(line))
    from PIL import Image, ImageDraw, ImageFont
    from draw_machine import INK, PAPER, picture
    size, band = 400, 118
    im = Image.new("RGB", (cols * size, len(items) // cols * (size + band)), PAPER)
    pen = ImageDraw.Draw(im)
    for i, it in enumerate(items):
        if it:
            r, t, mats = it
            pic = picture(Design(*(np.asarray(x) for x in r["design"])), mats, "", r["prof"].omega, size).crop((0, 30, size, size + 30))
            x, y = i % cols * size, i // cols * (size + band)
            im.paste(pic, (x, y + band))
            for k, line in enumerate(t.split("\n")[:7]):
                pen.text((x + 10, y + 8 + 15 * k), line, fill=INK, font=ImageFont.load_default(size=13))
    im.save(out / "lineage.png")


def _flows(a, mats, causes):
    """[8] per probe, watts: what one flat design takes in and gives out, and the most the flows and hands could have given."""
    p, i = measure(Design(*(v.reshape(K.DESIGN_SHAPE) for v in a)), mats, causes)
    speed, wind, temp = (jnp.array([q[j] for q in PROBES])[:, None] for j in range(3))
    y = jnp.arange(K.N_BLOCKS) // 4 % 5
    rho_v3 = jnp.where((y == 0) & (temp > 0), 1000 * speed ** 3, jnp.where(y >= 2, causes.air * wind ** 3, 0.))
    one = i["steam"] / jnp.maximum(i["same"].sum(1), 1)                      # several cylinders may share a boiler
    boiler = (i["boil_w"] * one).sum(1) * (i["heat_w"] > 0)                  # nothing is counted where it breaks
    # cylinders that draw in flame can use no more hot gas than the fires make: m3/s of it, times the bench's own .12 of an atmosphere
    hot = i["t_fire"].max(-1)
    gas = 1.25 * i["heat_w"] / 3e6 / causes.air * (hot + 273) / 288
    flame = .12 * 1e5 * causes.air / 1.2 * gas * jnp.maximum(hot - 150, 0) / (hot + 273)
    return dict(flame=flame, engine=i["steam_w"], ok=p.ok, work=i["work"].sum(1), hands=i["hands_w"], flow=i["flow_w"], steam=jnp.where(boiler > 1, i["steam_w"], 0.), pulse=i["pulse_w"], burned=i["heat_w"],
                heat_out=i["charge_w"] + i["warm_w"], boiler=boiler, betz=.593 * .5 * ((a[0] == PART["paddle"]) * rho_v3 * _lanes(a[0]) ** 3).sum(1),
                arms=75. * jnp.minimum((a[0] == PART["handle"]).sum(), 8))


def audit(out):
    """Every blueprint and every contraption standing in a yard at the end, checked for watts from nowhere."""
    flows, worst, n = jax.jit(jax.vmap(_flows, (0, None, None))), {}, 0
    over_drawn = []
    for path in sorted(Path(out).glob("*_*.pkl")):
        w, log = pickle.loads(path.read_bytes())
        y = w.learn.invent["yard"]
        a = np.asarray(yard.unpack(jnp.asarray(y["blocks"][np.asarray(y["q"]) > 0])))
        a = np.concatenate([a, [np.stack([x.reshape(-1) for x in r["design"]]) for r in log["designs"]]]).astype(np.int32)
        for i in range(0, len(a), 400):
            b = np.zeros((400, 3, K.N_BLOCKS), np.int32)
            b[:len(a[i:i + 400])] = a[i:i + 400]
            f = jax.device_get(flows(jnp.asarray(b), jax.tree.map(jnp.asarray, w.mats), jax.tree.map(jnp.asarray, w.causes)))
            over = lambda x, y: float((x / (y + 1) * f["ok"][:, None]).max())
            for k, v in dict(work_from_all_that_drives_it=over(f["work"], f["hands"] + f["flow"] + f["engine"] + f["pulse"]), hands_from_75_watts_each=over(f["hands"], f["arms"][:, None]),
                             flow_from_what_betz_allows=over(f["flow"], f["betz"]), work_of_steam_from_boiler_heat=over(f["steam"], f["boiler"]),
                             heat_out_from_fuel_burned=over(f["heat_out"] + f["boiler"], f["burned"])).items():
                worst[k] = max(worst.get(k, 0.), v)
            # which blueprints pull harder than their fire's gas allows (the yards come first in `a`, the blueprints last)
            draw = np.where(f["boiler"] > 1, 0, f["engine"] / (f["flame"] + 1)).max(1) * f["ok"]
            worst["flame_engines_from_the_gas_of_their_fires"] = max(worst.get("flame_engines_from_the_gas_of_their_fires", 0.), float(draw.max()))
            for j in np.flatnonzero(draw[:len(a[i:i + 400])] > 1.02):
                if i + j >= len(a) - len(log["designs"]):
                    r = log["designs"][i + j - len(a) + len(log["designs"])]
                    over_drawn.append(dict(run=path.stem, id=r["id"], year=r["step"] // YEAR + 1, times=round(float(draw[j]), 1), seasons_in_use=r["use"]))
        n += len(a)
    res = dict(designs=n, largest_share={k: round(v, 3) for k, v in worst.items()}, flame_engines_with_more_pull_than_gas=over_drawn)
    (Path(out) / "audit.json").write_text(json.dumps(res))
    print(json.dumps(res))


def forget(out, years=20):
    """The same valley twice from the end of a run: once as it is, once with the know-how of its commonest machine wiped from
    every living head. Nothing else is touched, the machines and the people least of all."""
    copies, res = jax.jit(lambda w, d: jnp.where((w.sites.machine == d) & w.sites.alive[:, None], w.sites.count, 0).sum()), {}
    f = Path(out) / "forget.json"
    if f.exists():
        res = json.loads(f.read_text())
    for path in sorted(Path(out).glob("*_*.pkl")):
        if path.stem in res:
            continue
        w0, log = pickle.loads(path.read_bytes())
        w0 = jax.tree.map(jnp.asarray, w0)
        w0 = w0.replace(key=jax.random.wrap_key_data(w0.key))
        m, c = np.asarray(w0.sites.machine), np.asarray(w0.sites.count * w0.sites.alive[:, None])
        n = np.bincount(np.clip(m, 0, None).reshape(-1), (c * (m >= 0)).reshape(-1), minlength=CFG.max_designs) * (np.asarray(w0.lib.knowers) > 0)
        d = int(n.argmax())
        row = dict(design=log["slot"].get(d), copies_before=float(n[d]), knowers_before=int(w0.lib.knowers[d]))
        for arm in ("remembered", "forgotten"):
            w = w0
            if arm == "forgotten":
                bit = jnp.zeros(K.KNOW_WORDS, jnp.uint32).at[d // 32].set(jnp.uint32(1) << (d % 32))
                w = w.replace(ppl=w.ppl.replace(know=w.ppl.know & ~bit))
            row[arm], row[arm + "_knowers"], born = [], [], int(w0.lib.step[d])
            for _ in range(years):
                for _ in range(4):
                    w, _ = season(w)
                same = bool(w.lib.alive[d]) and int(w.lib.step[d]) == born                 # its number may have passed to another machine
                row[arm].append(float(copies(w, d)) if same else 0.)
                row[arm + "_knowers"].append(int(w.lib.knowers[d]) if same else 0)
        res[path.stem] = row
        f.write_text(json.dumps(res, indent=1))
        print(path.stem, json.dumps(row), flush=True)


def hunch_world(seed):
    """Four places that never change (river, breezy, windy, cold and still), each with plenty of time to tinker."""
    S, Q, n = HCFG.max_sites, HCFG.max_people, 160
    w, c, q = empty_world(HCFG, jax.random.key(seed)), jnp.arange(HCFG.max_sites), jnp.arange(HCFG.max_people)
    al = q < n
    f = lambda *x: jnp.array(x, jnp.float32)
    w = w.replace(step=jnp.int32(2000), next_uid=jnp.int32(n), mats=testbed.mats(True), water=w.water.replace(speed=w.water.speed.at[c].set(f(2.2, 1.2, 0, 0))),
                  sky=w.sky.replace(wind=w.sky.wind.at[c].set(f(2, 8, 11, 1)), temp=w.sky.temp.at[c].set(f(12, 10, 8, -5))),
                  ppl=w.ppl.replace(alive=al, uid=jnp.where(al, q, -1), site=jnp.where(al, q % S, -1), health=al * 1.,
                                    temper=jax.random.uniform(jax.random.key(3), (Q, 8), minval=-1), job=jnp.where(q % 12 < 4, J["invent"], J["work"])),
                  sites=w.sites.replace(alive=c < S, uid=c, cell=c, pop=c * 0 + 60, labour=jnp.zeros((S, 10)).at[:, J["invent"]].set(15.).at[:, J["work"]].set(3.), want=jnp.ones((S, 8)) * .45,
                                        stock=jnp.zeros((S, K.N_MATS)).at[:, jnp.array([0, 1, 4, 5, 6, 7, 9, 11])].set(5.)))
    return invent.init(w, HCFG, None)


HCFG = Cfg(16, 256, 4, 64, 128, 4)


def _tinker(w):
    def week(w, _):
        w = invent.step(w.replace(ev=events.clear(w.ev)), HCFG, None, jax.random.fold_in(w.key, w.step))
        return w.replace(step=w.step + 1), None
    return jax.lax.scan(week, w, length=65)[0]


tinker = jax.jit(_tinker)


def hunch_test(seeds, out, seconds):
    """Blind against guided, eight checkpoints each. Every seed counts once: its lead
    is averaged over the checkpoints. Score: over all niches of all four places, the mean share reached of the
    best quality any run ever got there."""
    out, t0 = Path(out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for arm, trust in (("blind", 0.), ("guided", 2.)):
            path = out / f"hunch_{arm}_{seed}.npy"
            if path.exists() or time.time() - t0 > seconds:
                continue
            w = hunch_world(seed)
            w = w.replace(learn=w.learn.replace(invent={**w.learn.invent, "trust": jnp.float32(trust)}))
            q = []
            for _ in range(8):
                w = tinker(w)
                q.append(np.asarray(w.learn.invent["yard"]["q"]))
            np.save(path, np.stack(q))
    done = [s for s in seeds if all((out / f"hunch_{a}_{s}.npy").exists() for a in ("blind", "guided"))]
    if len(done) < 2:
        print("two seeds at least; run again to go on")
        return
    q = {a: np.stack([np.load(out / f"hunch_{a}_{s}.npy") for s in done]) for a in ("blind", "guided")}      # [seed, time, site, niche]
    best = np.maximum(*(x.max((0, 1)) for x in q.values()))
    score = {a: (x / np.maximum(best, 1e-9))[..., best > 0].mean(-1) for a, x in q.items()}
    d = score["guided"] - score["blind"]
    m = d.mean(1)
    say = lambda x: [round(float(v), 4) for v in x]
    res = dict(seeds=done, average_lead=round(float(m.mean()), 4), its_standard_error=round(float(m.std(ddof=1) / len(m) ** .5), 4), prototypes_at_checkpoint=[65 * (i + 1) * invent.per_week(HCFG)[0] for i in range(8)], **{a: say(x.mean(0)) for a, x in score.items()},
               guided_minus_blind=say(d.mean(0)), standard_error=say(d.std(0, ddof=1) / len(done) ** .5),
               seeds_where_guided_was_ahead=(d > 0).sum(0).tolist())
    (out / "hunch.json").write_text(json.dumps(res))
    print(json.dumps(res))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["run", "report", "hunch", "audit", "forget"])
    a.add_argument("--stuff", nargs="+", default=["clay"], choices=[*STUFF, "all"])
    a.add_argument("--seed", type=int, nargs="+", default=[1])
    a.add_argument("--years", type=int, default=300)
    a.add_argument("--seconds", type=float, default=1e9)
    a.add_argument("--out", default="runs/valley")
    a.add_argument("--without", choices=["hunch", "powers"])
    a.add_argument("--set", nargs="*", default=[], help="for tuning, before anything is compiled: CHORE=.5")
    n = a.parse_args()
    without(n.without)
    for x in n.set:
        k, v = x.split("=")
        setattr(yard if k.startswith("yard.") else invent, k.split(".")[-1], type(getattr(yard if k.startswith("yard.") else invent, k.split(".")[-1]))(v))
    if n.what == "run":
        t0, reached = time.time(), {(m, s): (Path(n.out) / f"{m}_{s}.txt") for s in n.seed for m in (STUFF if "all" in n.stuff else n.stuff)}
        while time.time() - t0 < n.seconds:
            behind = {k: int(p.read_text()) if p.exists() else 0 for k, p in reached.items()}
            k = min(behind, key=behind.get)
            if behind[k] >= n.years:
                break
            run(*k, min(n.years, behind[k] + 50), n.out, n.seconds - (time.time() - t0), n.without)
    elif n.what == "hunch":
        hunch_test(n.seed, n.out, n.seconds)
    elif n.what in ("audit", "forget"):
        globals()[n.what](n.out)
    else:
        report(n.out)
