#!/usr/bin/env python
"""Do two planets grow different industries, more than one planet does under other dice? And if a god changes one thing about a
planet, does its industry change with it?

  tools/heavy.sh nice .venv/bin/python tools/differ.py run --seeds 220 221 --dice 3 --out runs/score/differ.json
  tools/heavy.sh nice .venv/bin/python tools/differ.py run --seeds 221 --dice 3 --name flatter --acts '[{"type": ...}]' --out ...
  python tools/differ.py test --out runs/score/differ.json            the test, over the untouched planets
  python tools/differ.py causes --out runs/score/differ.json          what the changed planets did (needs cause_plan in the file)
  python tools/differ.py show --out runs/score/differ.json

Runs whole planets the way tools/scorecard.py does (same step, same counting) and notes a little more: machine work that found a
use, what work there was to do, and the weather and water where people live. The rules of the test are in PLAN; they were written
down before the first run and are saved in the results before anything else. `run` stops after --minutes and carries on when
called again (exit code 3 = more to do). --acts are god actions done in the first week, before anybody has lived a day.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecard as SC  # noqa: E402  (sets up paths and the compile cache)
import jax
import jax.numpy as jnp
import numpy as np

from kindling import world
from kindling.core import config as K
from kindling.core.grid import make_grid
from kindling.core.names import E, EFFECTS
from kindling.economy import machines, needs

PLAN = dict(
    question="Is the difference in industry between planets clearly larger than between reruns of one planet?",
    planets=list(range(220, 228)), dice=3, tier="test", years=80,
    distance="scorecard.industry: share of machine work that would have to be another task, come from another power or be done by "
             "machines of another main material; mean of the three. Whole 80 years.",
    left_out="runs whose machines do the work of fewer than scorecard.HANDS_MIN people",
    statistic="mean distance over pairs of runs of different planets minus mean distance over pairs of runs of one planet",
    test="20000 random reassignments of the runs to planets, group sizes kept, one-sided, numpy seed 1",
    verdict="'clearly larger' needs all of: p < 0.01; between / within >= 1.5; p < 0.05 whichever single planet is left out",
    also=["task, power and material each on their own",
          "the same with only work that found a use (output above what the place could use is not counted)",
          "how often the most alike run is a rerun of the same planet, against what blind guessing gives",
          "Mantel test: do planets whose maps differ more (land means of temperature, wind, river speed, soil water, forest, each "
          "divided by its spread) differ more in industry? 20000 shuffles of the planets"],
    pair="the two most different planets: largest mean distance over their 9 pairs of runs")

HERE = ["speed", "wind", "temp", "moist", "forest", "dry"]
LAND = ["speed", "wind", "temp", "moist", "forest"]
NOTES = {}
_run = machines.run


def run(w, n):
    """machines.run, with a note of what work found a use. Changes nothing."""
    out = _run(w, n)
    got, share, si, lib = out[0], out[4], w.sites, w.lib
    d = jnp.clip(si.machine, 0)
    on = (si.machine >= 0) & (si.count > 0) & si.alive[:, None] & lib.alive[d]
    copies = jnp.where(on, si.count * share, 0.)
    src, _ = SC._sources(w, n, d)
    eff = jnp.einsum("sp,skpe->ske", machines.weights(w.water.speed[n.cell], w.sky.wind[n.cell], n.temp), lib.prof.effect[d]) * copies[..., None]
    # what the place could use; a furnace is only fired for a charge worth melting, so all of that counts
    use = jnp.where(jnp.arange(K.N_EFFECTS) == E["smelt"], got, jnp.minimum(got, n.load))
    eff = eff * (use / jnp.maximum(eff.sum(1), 1e-9))[:, None] * needs.UNIT
    fire = jax.nn.one_hot(3, len(SC.SOURCES))
    hot = jnp.isin(jnp.arange(K.N_EFFECTS), jnp.array([E["warm"], E["smelt"]]))
    burns = (lib.prof.fuel[d].max(-1) > 1)[..., None, None]
    by = jnp.where(hot[None, None, :, None] & burns, fire, src[:, :, None, :])
    frame = jnp.argmax(lib.prof.mass[d], -1)
    pop, c = n.pop, n.cell
    land = w.land.height > 0
    at = dict(speed=w.water.speed, wind=w.sky.wind, temp=w.sky.temp, moist=w.water.moist, forest=w.life.forest)
    NOTES.update(x_use=(eff[..., None] * by).sum((0, 1)), x_stuff=SC._by_design(eff.sum(-1), frame, on, K.N_MATS),
                 x_load=(n.load * needs.UNIT).sum(0),
                 x_here=jnp.stack([(pop * (at[k][c] if k != "dry" else n.dry)).sum() for k in HERE]),
                 x_land=jnp.stack([(land * at[k]).sum() / jnp.maximum(land.sum(), 1) for k in LAND]),
                 x_stand=(jnp.where(on, si.count, 0.)[..., None] * src).sum((0, 1)))
    return out


_watch, _Tally, _result = SC.watch, SC.Tally, SC.result


def watch(w, cfg, luck):
    w2, seen = _watch(w, cfg, luck)
    return w2, {**seen, **NOTES}


class Tally(_Tally):
    def __init__(self):
        super().__init__()
        self.more = {}

    def week(self, y):
        yr = self.weeks // SC.YEAR
        for k in ("x_use", "x_stuff", "x_load", "x_here", "x_land", "x_stand"):
            v = self.more.setdefault(k, [])
            if len(v) <= yr:
                v.append(np.zeros(y[k].shape))
            v[yr] += y[k]
        v = self.more.setdefault("people", [])
        if len(v) <= yr:
            v.append(0.)
        v[yr] += float(np.where(y["s_alive"], y["s_pop"], 0).sum())
        return super().week(y)


def result(t, w, years):
    from kindling.materials import describe_material
    r, m = _result(t, w, years), t.more
    use, stuff, n = np.array(m["x_use"]), np.sum(m["x_stuff"], 0), max(sum(m["people"]), 1)
    props = np.asarray(w.mats.props)
    kinds = {}
    for i in np.flatnonzero(stuff > 0):
        k = SC.LIVING[i] if i < K.N_LIVING else SC.stuff(describe_material(props[i]))
        kinds[k] = kinds.get(k, 0) + float(stuff[i])
    name = lambda names, x: {a: round(float(b), 5) for a, b in zip(names, x)}
    r["differ"] = dict(
        used=dict(hands=float(use.sum() / t.weeks), task=name(EFFECTS, use.sum((0, 2))), power=name(SC.SOURCES, use.sum((0, 1))), stuff=kinds),
        table=use.sum(0).round(2).tolist(),                                                   # [task][power], worker-weeks
        decades=[dict(task=name(EFFECTS, x.sum((0, 2))), power=name(SC.SOURCES, x.sum((0, 1)))) for x in np.array_split(use, max(len(use) // 10, 1))],
        todo=name(EFFECTS, np.sum(m["x_load"], 0) / n), here=name(HERE, np.sum(m["x_here"], 0) / n),
        land=name(LAND, np.sum(m["x_land"], 0) / t.weeks), standing=name(SC.SOURCES, np.sum(m["x_stand"], 0) / t.weeks))
    return r


def world_of(cfg, seed, acts):
    w = _create(cfg, seed)
    if acts:
        from kindling import god
        g = make_grid(cfg.n_face)
        for a in acts:
            w = god.apply(w, cfg, g, a)
            w = w.replace(ev=w.ev.replace(n=jnp.int32(0), kind=jnp.zeros_like(w.ev.kind)))
    return w


_create = world.create


def slim(r):
    """What the results file keeps of a run."""
    i = r["industry"]
    return dict(seed=r["seed"], luck=r["luck"], name=r["name"], acts=r["acts"], people=r["people"]["headcount"][9::10], extinct=r["people"]["extinct"],
                industry=dict(what=i["what"], kinds=i["kinds"], designs_used=i["designs_used"], tonnes=i["tonnes"], work=i["work"],
                              machines=[{k: m.get(k) for k in ("does", "by", "first", "last", "copies", "saved", "text")} for m in i["machines"][:6]]),
                differ=r["differ"], ms=r["speed"]["ms"])


def go(a, card):
    cfg, stop, fp = K.TIERS[a.tier], SC.Stop(a.minutes), SC.fingerprint()
    machines.run, SC.watch, SC.Tally, SC.result = run, watch, Tally, result
    acts = json.loads(a.acts) if a.acts else []
    world.create = lambda c, s: world_of(c, s, acts)
    f = SC.compile_watch(cfg)
    card.setdefault("source", fp)
    if card["source"] != fp:
        print(f"WARNING: these results began with source {card['source']}, this is {fp}")
    for luck in range(a.dice):
        for seed in a.seeds:
            if any((r["seed"], r["luck"], r["name"]) == (seed, luck, a.name) for r in card["runs"]):
                continue
            if stop:
                return False
            r = SC.run_one(f, cfg, seed, luck, a.years, a.work / f"{fp}-{a.name or 'as-is'}-{seed}-{luck}.npz", stop, 10, lambda s: print(a.name, s, flush=True))
            if r is None:
                return False
            card["runs"].append(slim(dict(seed=seed, luck=luck, name=a.name, acts=acts, source=fp, **r)))
            save(a.out, card)
    return True


def save(path, card):
    path.parent.mkdir(parents=True, exist_ok=True)
    SC.store.write_atomic(path, SC.store.dumps(card))


# ------------------------------------------------------------------------------------------------------------- the test

PARTS = ("task", "power", "stuff")


def far(x, y):
    d = [SC.apart(x[k], y[k]) for k in PARTS]
    return [sum(d) / 3, *d]


def table(whats):
    n = len(whats)
    D = np.zeros((4, n, n))
    for i in range(n):
        for j in range(i):
            D[:, i, j] = D[:, j, i] = far(whats[i], whats[j])
    return D


def split(D, who):
    """(mean between, mean within) for a square table and the planet of each run"""
    same = who[:, None] == who[None]
    up = np.triu(np.ones_like(same), 1).astype(bool)
    return D[up & ~same].mean(), D[up & same].mean()


def shuffle_test(D, who, times=20000):
    rng = np.random.default_rng(1)
    b, w = split(D, who)
    n = sum(np.subtract(*split(D, rng.permutation(who))) >= b - w - 1e-12 for _ in range(times))
    return dict(between=round(b, 4), within=round(w, 4), ratio=round(b / w, 3), p=(n + 1) / (times + 1))


def enough(what):
    return what["hands"] >= SC.HANDS_MIN and all(sum(what[k].values()) > 0 for k in PARTS)


def judge(runs, get, single=True):
    runs = [r for r in runs if enough(get(r))]
    who, D = np.array([r["seed"] for r in runs]), table([get(r) for r in runs])
    out = dict(runs=len(runs), planets=len(set(who)), all=shuffle_test(D[0], who))
    if single:
        out.update({k: shuffle_test(D[i + 1], who) for i, k in enumerate(PARTS)})
    out["left_out"] = {str(s): shuffle_test(D[0][np.ix_(who != s, who != s)], who[who != s], 5000) for s in sorted(set(who))}
    E_ = D[0] + np.eye(len(who)) * 9
    count = {s: (who == s).sum() for s in who}
    out["found_again"] = dict(share=round(float((who[E_.argmin(1)] == who).mean()), 3),
                              blind=round(float(np.mean([(count[s] - 1) / (len(who) - 1) for s in who])), 3))
    a = out["all"]
    out["clearly_larger"] = bool(a["p"] < .01 and a["ratio"] >= 1.5 and max(x["p"] for x in out["left_out"].values()) < .05)
    seeds = sorted(set(who))
    P = np.array([[D[0][np.ix_(who == s, who == t)].mean() if s != t else 0 for t in seeds] for s in seeds])
    i, j = np.unravel_index(P.argmax(), P.shape)
    out["most_different"] = dict(planets=[int(seeds[i]), int(seeds[j])], distance=round(float(P.max()), 4))
    out["own_spread"] = {str(s): round(float(D[0][np.ix_(who == s, who == s)][np.triu_indices((who == s).sum(), 1)].mean()), 4) for s in seeds if (who == s).sum() > 1}
    out["pairs"] = {f"{s}-{t}": round(float(P[a, b]), 4) for a, s in enumerate(seeds) for b, t in enumerate(seeds) if a < b}
    M = np.array([np.mean([[r["differ"]["land"][k] for k in LAND] for r in runs if r["seed"] == s], 0) for s in seeds])
    M = M / M.std(0)
    G = np.sqrt(((M[:, None] - M[None]) ** 2).sum(-1))
    up = np.triu_indices(len(seeds), 1)
    c = lambda q: np.corrcoef(G[up], P[np.ix_(q, q)][up])[0, 1]
    rng, real = np.random.default_rng(1), c(np.arange(len(seeds)))
    n = sum(c(rng.permutation(len(seeds))) >= real - 1e-12 for _ in range(20000))
    out["map"] = dict(correlation=round(float(real), 3), p=(n + 1) / 20001)
    return out


def whats():
    return dict(standard=lambda r: r["industry"]["what"], used=lambda r: r["differ"]["used"])


def test(card):
    runs = [r for r in card["runs"] if not r["name"] and r["seed"] in card["plan"]["planets"]]
    card["test"] = {k: judge(runs, g) for k, g in whats().items()}
    for k, t in card["test"].items():
        print(f"{k}: {t['runs']} runs of {t['planets']} planets. Clearly larger: {'YES' if t['clearly_larger'] else 'NO'}")
        for p in ("all", *PARTS):
            x = t[p]
            print(f"  {p:<6} between {x['between']:.3f}  within {x['within']:.3f}  ratio {x['ratio']:.2f}  p {x['p']:.4f}")
        print(f"  worst p with one planet left out {max(x['p'] for x in t['left_out'].values()):.4f}; nearest run is a rerun {t['found_again']}")
        print(f"  map and industry {t['map']}; most different {t['most_different']}; own spread {t['own_spread']}")


def spread(D, who, times=4000):
    """2.5-97.5% range of between / within when the planets are drawn again with replacement"""
    rng, seeds, out = np.random.default_rng(1), sorted(set(who)), []
    P = {(s, t): D[np.ix_(who == s, who == t)] for s in seeds for t in seeds}
    own = {s: P[s, s][np.triu_indices(len(P[s, s]), 1)].mean() for s in seeds}
    for _ in range(times):
        k = rng.choice(seeds, len(seeds))
        b = [P[s, t].mean() for i, s in enumerate(k) for t in k[:i] if s != t]
        if b:
            out.append(np.mean(b) / np.mean([own[s] for s in k]))
    return np.percentile(out, [2.5, 97.5]).round(2).tolist()


def flat(card):
    """Where the difference gets lost: between the work there is to do and the work that gets done. Chosen after the test was seen."""
    runs = [r for r in card["runs"] if not r["name"] and r["seed"] in card["plan"]["planets"]]
    who, out = np.array([r["seed"] for r in runs]), {}
    for k, get in dict(work_there_is=lambda r: r["differ"]["todo"], work_done=lambda r: r["differ"]["used"]["task"],
                       power=lambda r: r["differ"]["used"]["power"], material=lambda r: r["differ"]["used"]["stuff"]).items():
        D = np.array([[SC.apart(get(x), get(y)) for y in runs] for x in runs])
        b, w = split(D, who)
        out[k] = dict(between=round(float(b), 3), within=round(float(w), 3), ratio=round(float(b / w), 2), range=spread(D, who))
    for k, get in whats().items():
        out[f"all_{k}"] = dict(range=spread(table([get(r) for r in runs])[0], who))
    card["flat"] = out
    for k, x in out.items():
        print(f"  {k:<14}", x)


def causes(card):
    """What each god-made change did to the industry, next to the same planet left alone and to the other planet of the pair."""
    part = lambda d, k: d.get(k, 0) / max(sum(d.values()), 1e-9)
    see = dict(people=lambda r: r["people"][-1], river_share=lambda r: part(r["differ"]["used"]["power"], "river"),
               fire_share=lambda r: part(r["differ"]["used"]["power"], "fire"), warm_share=lambda r: part(r["differ"]["used"]["task"], "warm"),
               lift_share=lambda r: part(r["differ"]["used"]["task"], "lift"),
               lift_hands=lambda r: part(r["differ"]["used"]["task"], "lift") * r["differ"]["used"]["hands"],
               river_speed_at_towns=lambda r: r["differ"]["here"]["speed"], warmth_at_towns=lambda r: r["differ"]["here"]["temp"])
    get = lambda seed, name: sorted((r for r in card["runs"] if (r["seed"], r["name"]) == (seed, name)), key=lambda r: r["luck"])
    pair, out = card["cause_plan"]["pair"], {}
    apart = lambda a, b: round(float(np.mean([far(x["differ"]["used"], y["differ"]["used"])[0] for x in a for y in b])), 3)
    for seed, name in sorted({(r["seed"], r["name"]) for r in card["runs"] if r["name"]}):
        new, old = get(seed, name), get(seed, "")
        o = {k: dict(as_is=[round(float(f(r)), 3) for r in old], changed=[round(float(f(r)), 3) for r in new]) for k, f in see.items()}
        o["within_as_is"] = round(float(np.mean([far(x["differ"]["used"], y["differ"]["used"])[0] for i, x in enumerate(old) for y in old[:i]])), 3)
        o["changed_from_as_is"] = apart(new, old)
        if seed in pair:
            other = get(pair[1 - pair.index(seed)], "")
            o["to_other_planet"] = dict(as_is=apart(old, other), changed=apart(new, other))
        if len(new) > 1:
            o["within_changed"] = round(float(np.mean([far(x["differ"]["used"], y["differ"]["used"])[0] for i, x in enumerate(new) for y in new[:i]])), 3)
        out[f"{seed} {name}"] = o
        print(seed, name)
        for k, x in o.items():
            print(f"    {k:<22}", x)
    card["causes"] = out


def show(card):
    top = lambda d: SC._join(d, 4)
    for r in sorted(card["runs"], key=lambda r: (r["seed"], r["name"], r["luck"])):
        w, d = r["industry"]["what"], r["differ"]
        print(f"{r['seed']}{' ' + r['name'] if r['name'] else ''} dice {r['luck']}: people {r['people'][-1]}, machines do the work of {w['hands']:.1f} ({d['used']['hands']:.1f} of use)")
        for n, x in (("counted", w), ("of use", d["used"])):
            print(f"    {n:<8}{top(x['task'])} | {top(x['power'])} | {top(x['stuff'])}")
        print(f"    to do   {top(d['todo'])}   where people live: " + " ".join(f"{k} {v:.2f}" for k, v in d["here"].items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=["plan", "run", "test", "causes", "show"])
    p.add_argument("--seeds", type=int, nargs="+", default=PLAN["planets"])
    p.add_argument("--dice", type=int, default=PLAN["dice"])
    p.add_argument("--tier", default=PLAN["tier"], choices=list(K.TIERS))
    p.add_argument("--years", type=int, default=PLAN["years"])
    p.add_argument("--name", default="", help="what to call the changed planet")
    p.add_argument("--acts", help="god actions as a JSON list, done in the first week")
    p.add_argument("--out", type=Path, default=SC.ROOT / "runs/score/differ.json")
    p.add_argument("--work", type=Path, help="where unfinished runs are kept (default: work/ beside --out)")
    p.add_argument("--minutes", type=float, default=13)
    a = p.parse_args()
    a.work = a.work or a.out.parent / "work"
    if bool(a.name) != bool(a.acts) and a.do == "run":
        p.error("--name and --acts belong together")
    card = SC.store.read_json(a.out)
    if card is None:
        card = dict(version=1, plan=PLAN, tier=a.tier, years=a.years, runs=[])
        save(a.out, card)
    if a.do == "run":
        done = go(a, card)
        if not done:
            print("NOT FINISHED. Saved; the same command carries on from here.")
            sys.exit(3)
    elif a.do == "test":
        test(card)
        flat(card)
        save(a.out, card)
    elif a.do == "causes":
        causes(card)
        save(a.out, card)
    elif a.do == "show":
        show(card)


if __name__ == "__main__":
    main()
