"""The law of materials, planets' minerals and slot keeping. Uses only core and materials."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kindling import materials as M
from kindling.materials.rocks import CHARCOAL
from kindling.core import config as K
from kindling.core.names import P, PROCESSES, N_PROPS
from kindling.core.state import empty_world

CFG = K.Cfg(2, 4, 2, 32, 2, 4)
HEAT, CRUSH, MIX, BURN, SPIN, PRESS, FERMENT = range(7)
KEY = jax.random.key(3)
WOOD, FIBRE, GRAIN, MEAT = [jnp.asarray(r) for r in M.LIVING]
D, STR, TGH, HRD, MLT, IGN, ENR, CON, FIB, TOX, FOO, TIT = range(N_PROPS)
LOT = 200
_lot = jax.jit(jax.vmap(M.react_full))      # one compiled shape for the whole file: compiling is what takes time


def many(a, b, frac, process, temp, keys):
    n, parts = a.shape[0], []
    for i in range(0, n, LOT):
        take = np.minimum(np.arange(i, i + LOT), n - 1)
        p, out = _lot(*(np.asarray(x)[take] for x in (a, b, frac, process, temp)), keys[take])      # numpy: no weak types, no recompiling
        parts.append((np.asarray(p), np.asarray(out)))
    return tuple(np.concatenate(x)[:n] for x in zip(*parts))


def one(a, b, frac, process, temp, key):
    full = lambda x, t: jnp.full(1, x, t)
    p, out = many(a[None], b[None], full(frac, jnp.float32), full(process, jnp.int32), full(temp, jnp.float32), key[None])
    return p[0], out[0]


_find = jax.jit(lambda w, cfg, *how: M.discover(M.step(w, cfg, None, None), *how), static_argnums=1)


def find(w, a, b, process, temp, ok=True):
    return _find(w, CFG, jnp.int32(a), jnp.int32(b), jnp.int32(process), jnp.float32(temp), jnp.asarray(ok))


def stuff(**kw):
    p = np.zeros(N_PROPS, np.float32)
    p[IGN] = 9999
    for k, v in kw.items():
        p[P[k]] = v
    return jnp.asarray(p)


CLAY = stuff(density=1850, strength=1.6, toughness=.36, hardness=1.2, melt=1560, conduct=.05, tight=.32)
SAND = stuff(density=1700, strength=1., toughness=.03, hardness=6.5, melt=1500, conduct=.06, tight=.05)
ORE = stuff(density=4900, strength=30, toughness=.1, hardness=5.5, melt=1300, conduct=.3, toxic=.03, tight=.2)
SOFT = stuff(density=8900, strength=150, toughness=.8, hardness=3, melt=1080, conduct=.9, tight=.95)
TIN = stuff(density=6200, strength=60, toughness=.5, hardness=1.7, melt=420, conduct=.7, tight=.92)
ACID = stuff(density=1550, strength=.2, toughness=.1, hardness=.4, melt=55, conduct=.1, toxic=.85, tight=.1)
OIL = stuff(density=930, strength=.2, toughness=.5, hardness=.2, melt=15, ignite=220, energy=30, toxic=.28, tight=.6)


def go(a, process, temp=20., b=None, frac=1., key=KEY):
    p, out = one(a, a if b is None else b, frac, process, temp, key)
    return np.asarray(p), float(out)


@pytest.fixture(scope="module")
def world():
    return M.init(empty_world(CFG, KEY), CFG, None)


@pytest.fixture(scope="module")
def planets():
    c = empty_world(CFG, KEY).causes
    rolls = [M.roll_minerals(k, c) for k in jax.random.split(jax.random.key(77), 64)]
    return [np.stack([np.asarray(r[i]) for r in rolls]) for i in range(3)]


def test_wood_chars_without_air_and_goes_to_ash_with_it():
    coal, out = go(WOOD, HEAT, 600.)
    assert coal == pytest.approx(CHARCOAL, rel=.03, abs=.01)
    assert coal[ENR] > 1.6 * WOOD[ENR] and coal[FIB] < .1 and .15 < out < .5
    ash, left = go(WOOD, BURN, 950.)
    assert ash[ENR] == 0 and ash[IGN] == 9999 and left < .1
    again, _ = go(jnp.asarray(coal), HEAT, 600.)
    assert abs(again[ENR] - coal[ENR]) < 1.5                    # charring charcoal is no trick
    assert go(WOOD, HEAT, 60.)[0] == pytest.approx(np.asarray(WOOD), rel=.02, abs=.03)


def test_clay_fires_hard_and_tight():
    pot, _ = go(CLAY, HEAT, 1050.)
    assert pot[HRD] > 4 and pot[TIT] > .6 and pot[STR] > 20 * CLAY[STR] and pot[TGH] < .3
    raw, _ = go(CLAY, HEAT, 300.)
    assert raw[HRD] < 2
    porous, _ = go(CLAY, HEAT, 1050., b=WOOD, frac=.7)          # burnt-out wood leaves pores
    assert porous[CON] < pot[CON] and porous[D] < pot[D]


def test_sand_melts_to_glass_and_ash_lowers_the_heat_needed():
    ash, _ = go(FIBRE, BURN, 950.)
    glass, _ = go(SAND, HEAT, 1600.)
    assert glass[TIT] > .85 and glass[TGH] < .1
    cold, _ = go(SAND, HEAT, 1130.)
    fluxed, _ = go(SAND, HEAT, 1130., b=jnp.asarray(ash), frac=.7)
    assert cold[TIT] < .3 and fluxed[TIT] > .8


def test_ore_needs_both_heat_and_fuel_to_give_metal():
    coal = jnp.asarray(go(WOOD, HEAT, 600.)[0])
    metal = lambda p: float(M.classes(jnp.asarray(p))[1])
    assert metal(go(ORE, HEAT, 1350., b=coal, frac=.7)[0]) > .9
    assert metal(go(ORE, HEAT, 1000., b=coal, frac=.7)[0]) < .1      # too cold
    assert metal(go(ORE, HEAT, 1350.)[0]) < .1                       # no fuel
    assert metal(go(ORE, HEAT, 1350., b=SAND, frac=.7)[0]) < .1      # not a fuel
    dust = jnp.asarray(go(ORE, CRUSH)[0])
    # crushed ore gives way at a heat where lumps hardly do
    assert metal(go(dust, HEAT, 1215., b=coal, frac=.7)[0]) > metal(go(ORE, HEAT, 1195., b=coal, frac=.7)[0]) + .3
    sludge = jnp.asarray(go(ORE, MIX, 20., b=ACID, frac=.55)[0])
    assert sludge[MLT] < .85 * ORE[MLT] and metal(go(sludge, HEAT, 1120., b=coal, frac=.7)[0]) > .9


def test_alloys_can_beat_both_parents_and_it_depends_on_the_planet():
    keys = jax.random.split(jax.random.key(5), 200)
    n = len(keys)
    p, _ = many(*[jnp.broadcast_to(x, (n, N_PROPS)) for x in (SOFT, TIN)], jnp.full(n, .7), jnp.full(n, HEAT), jnp.full(n, 1200.), keys)
    ratio = np.asarray(p[:, STR]) / float(SOFT[STR])
    assert (ratio > 1.4).mean() > .15 and (ratio < 1.15).mean() > .15
    same, _ = go(SOFT, HEAT, 1200., b=SOFT, frac=.5)
    assert same[STR] < 1.05 * SOFT[STR]
    cold, _ = go(SOFT, MIX, 20., b=TIN, frac=.7)                      # lumps in a sack do not alloy
    assert cold[STR] < 1.05 * SOFT[STR]


def test_carbon_hardens_some_metals_and_too_much_makes_them_brittle():
    iron = stuff(density=7800, strength=300, toughness=.7, hardness=4.2, melt=1530, conduct=.7, tight=.92)
    coal = jnp.asarray(go(WOOD, HEAT, 600.)[0])
    keys = jax.random.split(jax.random.key(6), 64)
    mix = lambda f: np.asarray(many(*[jnp.broadcast_to(x, (64, N_PROPS)) for x in (iron, coal)], jnp.full(64, f), jnp.full(64, HEAT), jnp.full(64, 1200.), keys)[0])
    some, lots = mix(.95), mix(.55)
    steel = some[:, STR] > 1.8 * 300
    assert steel.mean() > .4
    assert np.all(some[steel, TGH] > lots[steel, TGH] + .2) and np.all(lots[steel, MLT] < 1350)


def test_spinning_pressing_fermenting_cooking():
    rope, _ = go(FIBRE, SPIN)
    assert rope[STR] > 8 * FIBRE[STR] and rope[TGH] > .75
    cloth, _ = go(FIBRE, PRESS)
    assert cloth[TIT] > FIBRE[TIT] + .3
    drink, _ = go(GRAIN, FERMENT, 25.)
    assert drink[MLT] < 10 and drink[FOO] > .2
    spirit, _ = go(jnp.asarray(drink), HEAT, 200.)
    assert spirit[ENR] > 2 * drink[ENR] and spirit[IGN] < 130
    stew, _ = go(MEAT, HEAT, 180.)
    assert stew[FOO] > MEAT[FOO] and stew[TOX] < MEAT[TOX]
    flour, _ = go(GRAIN, CRUSH)
    assert flour[FOO] > 1.2 * GRAIN[FOO]
    assert go(GRAIN, FERMENT, 90.)[0][MLT] > 100                      # too hot to ferment
    fuel, _ = go(OIL, HEAT, 250.)
    assert fuel[ENR] > OIL[ENR] + 5


def test_everything_stays_finite_in_range_and_symmetric():
    k = jax.random.split(jax.random.key(1), 6)
    n = 4000
    lo = jnp.array([80, .05, 0, 0, -120, 60, 0, 0, 0, 0, 0, 0.])
    hi = jnp.array([22000, 3000, 1, 10, 3600, 9999, 60, 1, 1, 1, .5, 1.])
    a, b = (lo + (hi - lo) * jax.random.uniform(q, (n, N_PROPS)) for q in k[:2])
    a = a.at[:100].set(0.)                                            # dead slots, read by accident
    f, t = jax.random.uniform(k[2], (n,)), jax.random.uniform(k[3], (n,), minval=-200, maxval=5000)
    f = jnp.round(f * 1024) / 1024
    pr, keys = jax.random.randint(k[4], (n,), 0, 7), jax.random.split(k[5], n)
    p, out = many(a, b, f, pr, t, keys)
    assert np.isfinite(p).all() and (p >= lo - 1e-4).all() and (p <= hi + 1e-3).all()
    assert ((out >= 0) & (out <= 1)).all()
    q, out2 = many(b, a, 1 - f, pr, t, keys)
    # Exactly equal shares have no larger part to keep, and hair-thin gates amplify rounding, so allow a few.
    off = np.abs(np.asarray(M.distance(p, q)))
    assert np.quantile(off, .99) < .02


def test_near_inputs_give_near_outputs(planets):
    k = jax.random.split(jax.random.key(8), 5)
    raw = jnp.asarray(planets[0].reshape(-1, N_PROPS))
    n = 4000
    i, j = jax.random.randint(k[1], (2, n), 0, raw.shape[0])
    a, b = raw[i], raw[j]
    f = jnp.asarray(np.array([.55, .7, .3, .85]))[jax.random.randint(k[2], (n,), 0, 4)]
    t, pr = jax.random.uniform(k[3], (n,), minval=20, maxval=2200), jax.random.randint(k[4], (n,), 0, 7)
    keys = jnp.broadcast_to(KEY, (n,))
    p, _ = many(a, b, f, pr, t, keys)
    q, _ = many(a * 1.0005, b, f, pr, t + .5, keys)
    d = np.asarray(M.distance(p, q))
    assert np.quantile(d, .97) < .03 and d.max() < .5


def test_every_planet_is_livable_and_planets_differ(planets):
    props, kinds, route = planets
    assert ((props[..., HRD] > 5.4) & (props[..., STR] > 30)).any(1).all()
    easiest = route.min(1)
    assert (easiest <= 1320.).all()
    assert .2 < (easiest == 0).mean() < .8                            # some have native metal, some must smelt
    assert np.std(easiest[easiest > 0]) > 40
    assert len({tuple(sorted(r)) for r in kinds.tolist()}) > 55       # hardly any two share a geology
    assert ((props[..., HRD][:, 0] > 5)).all()


def test_same_seed_same_planet(world):
    w2 = M.init(empty_world(CFG, KEY), CFG, None)
    assert np.array_equal(world.mats.props, w2.mats.props)
    assert int(world.mats.alive.sum()) == K.N_RAW and np.array_equal(world.mats.props[:4], M.LIVING)


def test_discover_fills_merges_and_credits_truthfully(world):
    w, s = find(world.replace(step=jnp.int32(9)), 0, -1, HEAT, 600.)
    assert s == K.N_RAW and w.mats.alive[s] and w.mats.found[s] == 9 and w.mats.src[s].tolist() == [0, -1, HEAT]
    w2, s2 = find(w, 0, -1, HEAT, 620.)
    assert s2 == s and np.array_equal(w2.mats.props, w.mats.props)
    # Cold wood with a stone beside it is still just wood or stone: nothing new, no false credit.
    w3, s3 = find(w, 0, 4, MIX, 20.)
    assert s3 in (0, 4) and w3.mats.alive.sum() == w.mats.alive.sum()
    # Order of naming makes no difference.
    wa, sa = find(w, 4, 0, HEAT, 1100.)
    wb, sb = find(w, 0, 4, HEAT, 1100.)
    assert sa == sb and np.array_equal(wa.mats.props, wb.mats.props)
    w4, s4 = find(w, 0, -1, HEAT, 600., False)
    assert s4 == 0 and np.array_equal(w4.mats.alive, w.mats.alive)
    w5, s5 = find(w, 40, 0, HEAT, 600.)                               # a slot nobody has filled
    assert s5 == 40 and np.array_equal(w5.mats.alive, w.mats.alive)


def test_when_full_nothing_is_overwritten(world):
    r, w, n, ok = np.random.default_rng(4), world, [], []
    for _ in range(500):
        a, b = r.choice(np.flatnonzero(w.mats.alive), 2)
        w, s = find(w, a, b, r.integers(7), r.uniform(0, 2300))
        n.append(int(w.mats.alive.sum()))
        ok.append(bool(w.mats.alive[s]))
    assert np.all(np.diff(n) >= 0) and np.asarray(ok).all() and n[-1] > K.N_RAW + 10
    assert np.array_equal(w.mats.props[:K.N_RAW], world.mats.props[:K.N_RAW])
    full = w.replace(mats=w.mats.replace(alive=jnp.ones(K.N_MATS, bool)))
    f2, s = find(full, 0, -1, SPIN, 20.)
    assert np.array_equal(f2.mats.props, full.mats.props) and np.array_equal(f2.mats.src, full.mats.src)
    # What it is filed under is never clearly better at anything than what was truly made.
    made, _ = one(WOOD, WOOD, 1., SPIN, 20., full.key)
    assert float(jnp.max(M.uses(full.mats.props[s]) - M.uses(made))) < .12


def test_nothing_comes_from_nothing(planets):
    """Fire, ore, food and poison are never made out of stuff that had none, over two rounds of random work."""
    r, n = np.random.default_rng(2), 6000
    pool = np.concatenate([planets[0], np.broadcast_to(M.LIVING, (64, 4, N_PROPS))], 1)
    keys = jax.random.split(jax.random.key(77), 64)
    for _ in range(2):
        on = np.sort(r.integers(0, 64, n))
        a, b = (pool[on, r.integers(0, pool.shape[1], n)] for _ in "ab")
        f = r.choice(np.array([1, .95, .7, .55, .3, .05], np.float32), n)
        t = r.uniform(20, 2000, n).astype(np.float32)
        p, out = many(a, b, f, r.integers(0, 7, n).astype(np.int32), t, keys[on])
        assert np.isfinite(p).all() and np.isfinite(out).all() and out.max() <= 1
        put_in = f[:, None] * a + (1 - f[:, None]) * b
        assert (out * p[:, ENR] <= put_in[:, ENR] * 1.001 + .001).all()
        assert (out * p[:, FOO] <= 1.4 * put_in[:, FOO] + .002).all()
        assert (out * p[:, TOX] <= 1.1 * put_in[:, TOX] + .12).all()            # .12: ash is a little caustic
        ore = lambda x: np.asarray(M.classes(jnp.asarray(x))[2])
        b_in = np.where(f[:, None] < 1, b, a)
        assert ((ore(p) > .6) & (np.maximum(ore(a), ore(b_in)) < .3)).mean() < 5e-4
        first = np.searchsorted(on, np.arange(64))
        pool = np.concatenate([pool, np.stack([p[first + i] for i in range(20)], 1)], 1)


def test_working_metal_over_and_over_stops_paying():
    wire1, _ = go(SOFT, SPIN)
    assert 1.5 * SOFT[STR] < wire1[STR] < 1.8 * SOFT[STR]
    p, best = SOFT, 0.
    for i in range(12):                                      # draw, half melt, forge, draw again...
        p = jnp.asarray(go(p, [SPIN, HEAT, PRESS][i % 3], [20., 1095., 700.][i % 3])[0])
        best = max(best, float(p[STR]))
    assert best < 1.1 * wire1[STR]
    for thing in (ORE, FIBRE, jnp.asarray(wire1).at[CON].set(.52)):      # the last is barely a metal
        pressed = [go(thing, PRESS)[0]]
        for _ in range(8):
            pressed.append(go(jnp.asarray(pressed[-1]), PRESS)[0])
        assert pressed[-1][STR] < 1.15 * pressed[0][STR] and pressed[-1][CON] > .97 * pressed[0][CON]
    oily, _ = go(jnp.asarray(wire1), MIX, 20., b=OIL, frac=.55)
    assert oily == pytest.approx(wire1, rel=.05, abs=.05)      # oil does not glue wire into a solid


def test_weak_fuel_makes_weak_coal():
    feeble = stuff(density=2000, strength=2.5, toughness=.05, hardness=1.6, melt=120, ignite=240, energy=9, conduct=.05, tight=.1)
    coal, out = go(feeble, HEAT, 700.)
    assert coal[ENR] < 18 and coal[ENR] * out <= 9.01


@pytest.mark.parametrize("extreme", [dict(metal=0., water=.85, tectonics=1.), dict(metal=1., water=.1, tectonics=0.)])
def test_extreme_causes_are_still_livable(extreme):
    c = empty_world(CFG, KEY).causes.replace(**{k: jnp.float32(v) for k, v in extreme.items()})
    for k in jax.random.split(jax.random.key(13), 60):
        props, _, route = map(np.asarray, M.roll_minerals(k, c))
        assert np.isfinite(props).all() and route.min() <= 1320 and ((props[:, HRD] > 5.4) & (props[:, STR] > 30)).any()


def test_filing_never_misleads(world):
    """Fill the table, then see what late, dull results are filed under."""
    r, w = np.random.default_rng(11), world
    before = jax.tree.map(lambda x: (x.shape, x.dtype), w)
    kin = lambda p: int(np.argmax(M.classes(jnp.asarray(p))))
    wrong = seen = 0
    for i in range(700):
        a, b = r.choice(np.flatnonzero(w.mats.alive), 2)
        b, proc, t = (-1 if r.random() < .3 else b), r.integers(7), r.uniform(20, 1800)
        old = w.mats
        w, s = find(w, a, b, proc, t)
        if i > 500 and old.alive[s] and b < 0:
            made, _ = one(jnp.asarray(old.props[a]), jnp.asarray(old.props[a]), 1., proc, t, w.key)
            seen += 1
            wrong += kin(made) != kin(old.props[s])
            assert not (old.props[s][FOO] > .02 and made[FOO] < .01)
    assert seen > 30 and wrong / seen < .05
    assert jax.tree.map(lambda x: (x.shape, x.dtype), w) == before


def test_junk_input_is_harmless(world):
    for a, b, t in [(-1, 0, 500.), (99, 0, 500.), (0, 99, 500.), (0, 40, 500.)]:
        w, s = find(world, a, b, HEAT, t)
        assert s == a and np.array_equal(w.mats.props, world.mats.props)
    for t in (np.nan, np.inf, -np.inf):
        w, s = find(world, 0, 5, HEAT, t)
        assert np.isfinite(w.mats.props).all() and w.mats.alive[s]
    none = world.replace(mats=world.mats.replace(alive=jnp.zeros(K.N_MATS, bool)))
    w, s = find(none, 0, 1, HEAT, 800.)
    assert s == 0 and not w.mats.alive.any()


def test_long_runs_repeat_bit_for_bit(world):
    def run():
        r, w, slots = np.random.default_rng(6), world, []
        for _ in range(250):
            w, s = find(w, r.integers(0, K.N_MATS), r.integers(-1, K.N_MATS), r.integers(7), r.uniform(0, 2000))
            slots.append(int(s))
        return jax.device_get(w), slots
    (w1, s1), (w2, s2) = run(), run()
    assert s1 == s2 and w1.mats.props.tobytes() == w2.mats.props.tobytes() and w1.mats.src.tobytes() == w2.mats.src.tobytes()
    assert np.isfinite(w1.mats.props).all() and np.array_equal(w1.mats.props[:K.N_RAW], world.mats.props[:K.N_RAW])


def test_words_and_colours(world, planets):
    d = M.describe_material
    assert d(SOFT) == "a soft tough metal" and "timber" == d(WOOD)
    assert "melts over a campfire" in d(TIN) and "acid" in d(ACID) and "oil" in d(OIL)
    assert "hardens in a fire" in d(CLAY) and "hides metal" in d(ORE)
    for p in planets[0].reshape(-1, N_PROPS)[:200]:
        t = d(p)
        assert t and "  " not in t and len(t) < 90
    c = np.asarray(M.material_color(jnp.asarray(planets[0])))
    assert c.shape == (*planets[0].shape[:-1], 3) and (c > 0).all() and (c < 1).all()
    lum = lambda p: float(np.asarray(M.material_color(jnp.asarray(p))).mean())
    assert lum(go(WOOD, HEAT, 600.)[0]) < .03 < lum(WOOD) < lum(SOFT)
    h = np.asarray(M.habits(jnp.asarray(planets[0])))
    assert np.allclose(h.sum(-1), 1, atol=1e-5) and (h > 0).all()
