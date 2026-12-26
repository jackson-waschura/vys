"""What could a curious people make on this planet? Prints the materials reached in N tries.

    .venv/bin/python tools/material_tree.py --seeds 1 2 3 --steps 400

Each step someone picks stuff they have, a process and a heat they can reach, and works it: mostly at random, but
new stuff is tried more than old. How hot a furnace gets is only a stand-in here (`furnace`); in the simulation it
is measured by the workshop. Everything else is the real law and the real `discover`.
"""
import argparse
import functools
import jax
import jax.numpy as jnp
import numpy as np
from kindling.core import config as K
from kindling.core.names import P, PROCESSES
from kindling.core.state import empty_world
from kindling import materials as M

NAMES = ["wood", "fibre", "grain", "meat"]
CFG = K.Cfg(2, 4, 2, 32, 2, 4)


def furnace(mats):
    """Rough stand-in: hottest charge from the best fuel, limited by the best lining known."""
    p = mats.props
    org = M.classes(p)[0]
    flame = jnp.max(jnp.where(mats.alive, org * (300 + 36 * p[:, P["energy"]]) * (1 - .15 * p[:, P["toxic"]]), 0))
    lining = jnp.max(jnp.where(mats.alive & (p[:, P["energy"]] == 0) & (p[:, P["strength"]] > 12), .93 * p[:, P["melt"]], 0))
    return jnp.minimum(flame, lining), flame, lining


def planet(seed, **causes):
    w = empty_world(CFG, jax.random.key(seed))
    w = w.replace(causes=w.causes.replace(**{k: jnp.float32(v) for k, v in causes.items()}))
    return M.init(w, CFG, None)


@functools.partial(jax.jit, static_argnums=1)
def explore(w, steps, key):
    raw_heat = jnp.array([1., .55, .7, .35, .2])         # share of the reachable heat, the rest is cold work

    def one(carry, k):
        w, depth, heat_in = carry
        k = jax.random.split(k, 6)
        top = furnace(w.mats)[0]
        pull = jnp.where(w.mats.alive, .5 * jnp.minimum(depth, 4), -jnp.inf)   # new stuff draws attention
        a = jax.random.categorical(k[0], pull)
        b = jnp.where(jax.random.uniform(k[1]) < .3, -1, jax.random.categorical(k[2], pull))
        proc = jax.random.categorical(k[3], jnp.log(jnp.array([5., .7, 1., 1., .7, 1.2, .7])))
        t = top * raw_heat[jax.random.randint(k[4], (), 0, 5)]
        t = jnp.where(proc == PROCESSES.index("ferment"), 25., t)
        t = jnp.where((jax.random.uniform(k[5]) < .5) & (proc != 0) & (proc != 3), 20., t)
        old = w.mats.alive
        w, s = M.discover(w.replace(step=w.step + 1), a, b, proc, t)
        new = ~old[s]
        sa, sb, _ = w.mats.src[s]
        d = 1 + jnp.maximum(depth[sa], jnp.where(sb >= 0, depth[sb], 0))
        depth = jnp.where(new, depth.at[s].set(d), depth)
        heat_in = jnp.where(new, heat_in.at[s].set(t), heat_in)
        return (w, depth, heat_in), top
    z = jnp.zeros(K.N_MATS, jnp.int32)
    (w, depth, heat_in), tops = jax.lax.scan(one, (w, z, z + 0.), jax.random.split(key, steps))
    return w, depth, heat_in, tops


def label(props, m):
    return NAMES[m] if m < 4 else f"#{m} {M.material_kind(props[m])}"


def report(seed, steps, brief=False, **causes):
    w0 = planet(seed, **causes)
    w, depth, heat_in, tops = jax.device_get(explore(w0, steps, jax.random.key(1000 + seed)))
    p, m = w.mats.props, w.mats
    route = np.asarray(M.metal_route(jnp.asarray(p[4:16]), w0.key))
    print(f"\n=== planet {seed} ===")
    row = lambda i: (f"d{p[i,0]:6.0f} str{p[i,1]:6.0f} tgh{p[i,2]:.2f} hrd{p[i,3]:4.1f} melt{p[i,4]:5.0f} E{p[i,6]:3.0f} "
                     f"con{p[i,7]:.2f} fib{p[i,8]:.2f} tox{p[i,9]:.2f} food{p[i,10]:.2f} tight{p[i,11]:.2f}")
    if not brief:
        for i in range(4, 16):
            r = route[i - 4]
            note = "" if r > 9000 else "  [native metal]" if r == 0 else f"  [gives metal at {r:.0f} C]"
            print(f"  {i:2d} {M.describe_material(p[i])}{note}\n       {row(i)}")
        print("  -- made --")
        for i in np.argsort(np.where(m.alive, m.found, 9**9))[: m.alive.sum()]:
            if i < 16:
                continue
            a, b, pr = m.src[i]
            how = f"{PROCESSES[pr]} {label(p, a)}" + (f" + {label(p, b)}" if b >= 0 else "")
            print(f"  try {m.found[i]:4d} depth {depth[i]} at {heat_in[i]:4.0f} C  {i:2d} {M.describe_material(p[i])}   <- {how}\n       {row(i)}")
    marks = [0, steps // 8, steps // 4, steps // 2, steps - 1]
    metal = np.asarray(M.classes(p)[1]) > .5
    live = m.alive
    best = lambda q, mask: p[mask & live, q].max(initial=0)
    print(f"  furnace after {marks} tries: {[int(tops[i]) for i in marks]} C; {int(live.sum()) - 16} new stuffs, depth {depth.max()}; "
          f"metals {int((metal & live).sum())}, strongest metal {best(1, metal):.0f} MPa; hottest fuel {best(6, live):.0f} MJ/kg; "
          f"easiest metal {'native' if route.min() == 0 else f'{route.min():.0f} C'}")
    return w, depth, tops


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--metal", type=float, default=.5)
    a = ap.parse_args()
    for s in a.seeds:
        report(s, a.steps, a.brief, metal=a.metal)
