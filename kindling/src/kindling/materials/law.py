"""The law of materials: props of A, props of B, proportions, a process and a temperature -> new props.

How it is built. A process is only a bundle of drives (how hot, how much air, how much pressing, ...). Soft
classes read from the properties (how metallic, how ore-like, how burnable) weight a dozen small mechanisms, and
every mechanism runs every time. Nothing branches, so near inputs give near outputs, except that stuff whose burnable
content falls under 1 MJ/kg is declared fireproof at the very end.

Most mechanisms saturate: forging a forged bar or firing a fired pot changes little, so repeating one step
is no route to endless improvement.
"""
import jax
import jax.numpy as jnp
import numpy as np
from ..core.names import N_PROPS, P, PROCESSES

NO_FIRE = 9999.0
LO = np.array([80, .05, 0, 0, -120, 60, 0, 0, 0, 0, 0, 0], np.float32)
HI = np.array([22000, 3000, 1, 10, 3600, NO_FIRE, 60, 1, 1, 1, .5, 1], np.float32)
D, STR, TGH, HRD, MLT, IGN, ENR, CON, FIB, TOX, FOO, TIT = range(N_PROPS)
assert P["density"] == D and P["tight"] == TIT and P["melt"] == MLT

# Drives per process:   hot  air  grind press align bugs blend
NAMED_DRIVES = {"heat":    (1., .10, 0., 0., 0., 0., 1.),     # in a closed vessel or buried pile
                "crush":   (0., .20, 1., 0., 0., 0., .3),
                "mix":     (1., .25, 0., 0., 0., 0., 1.),
                "burn":    (1., .60, 0., 0., 0., 0., .7),     # open fire, damped
                "spin":    (1., .20, 0., .1, 1., 0., .5),
                "press":   (1., .15, 0., 1., 0., 0., .8),
                "ferment": (1., .30, 0., 0., 0., 1., .8)}
DRIVES = np.array([NAMED_DRIVES[p] for p in PROCESSES], np.float32)

N_WAVES = 24


def sg(x, at, width):
    return jax.nn.sigmoid((x - at) / width)


def gate(x, at, width):
    """Like `sg` for x >= 0, but exactly 0 at x = 0 and below: what does not happen leaves no trace however often repeated."""
    floor = 1 / (1 + np.exp(at / width))
    return jnp.maximum(sg(x, at, width) - floor, 0.) / (1 - floor)


def brittle(tough, loss):
    """Metal losing toughness. It stays just tough enough to be known as metal, or it would pass for ore."""
    return jnp.maximum(tough * (1 - loss), jnp.minimum(tough, .16))


class Stuff:
    """Twelve separate scalars that read like a property vector: x[STR], x.at[STR].set(...).
    Keeps the law free of array scatters, which would make it several times slower to compile."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = tuple(v)

    def __getitem__(self, i):
        return self.v[i[-1] if isinstance(i, tuple) else i]

    @property
    def at(self):
        return _At(self)


class _At:
    def __init__(self, x):
        self.x = x

    def __getitem__(self, i):
        v = self.x.v
        to = lambda new: Stuff(v[:i] + (new,) + v[i + 1:])
        out = _At(None)
        out.set, out.multiply = to, lambda y: to(v[i] * y)
        out.add, out.min = lambda y: to(v[i] + y), lambda y: to(jnp.minimum(v[i], y))
        return out


def split(p):
    return Stuff(p[i] for i in range(N_PROPS))


def lerp(a, b, t):
    if isinstance(a, Stuff):
        return Stuff(x if x is y else x + (y - x) * t for x, y in zip(a.v, b.v))
    return a + (b - a) * t


def scale(p):
    """Properties on comparable 0..1 axes (logs for density and strength)."""
    p = p if isinstance(p, Stuff) else jnp.asarray(p)
    lg = lambda i: jnp.log(jnp.clip(p[..., i], LO[i], HI[i]) / LO[i]) / np.log(HI[i] / LO[i])
    burn = sg(p[..., ENR], 1.5, .4)
    return jnp.stack([lg(D), lg(STR), p[..., TGH], p[..., HRD] / 10, (p[..., MLT] + 120) / 3720,
                      burn * (1 - jnp.clip(p[..., IGN], 0, 1000) / 1000), p[..., ENR] / 50, p[..., CON], p[..., FIB],
                      p[..., TOX], p[..., FOO] / .4, p[..., TIT]], -1)


def classes(p):
    """How far stuff behaves as each class, 0..1: (burnable, metal, ore, stone). They sum to 1."""
    org = sg(p[..., ENR], 3., .6)
    met = (1 - org) * sg(p[..., CON], .5, .035) * sg(p[..., TGH], .1, .025)
    # An ore is a brittle solid that conducts a little: metal is locked inside it.
    ore = (1 - org) * (1 - met) * sg(p[..., CON], .16, .012) * sg(p[..., MLT], 400., 60.) * (1 - sg(p[..., TGH], .3, .03))
    return org, met, ore, (1 - org) * (1 - met) - ore


def worked(p, met):
    """Strength factor a metal owes to its present form: 1.7 when drawn to wire, down to .7 when full of holes.
    It can be read back off the props, so drawing, melting and drawing again gains nothing."""
    wire = sg(p[..., FIB], .4, .05)
    return 1 + met * (.7 * wire - .3 * (1 - sg(p[..., TIT], .68, .04)) * (1 - wire))


def metal_limit(hard):
    """MPa. A metal is only as strong as it is hard, so no chain of treatments makes a soft metal strong."""
    return 48 * jnp.exp(.5 * hard)


def _hidden(key):
    k = jax.random.split(jax.random.fold_in(key, 0x4A7), 4)
    w = jax.random.normal(k[0], (N_WAVES, 6)) * 3.6
    b = jax.random.uniform(k[1], (N_WAVES,)) * 2 * jnp.pi
    c = jax.random.normal(k[2], (6, N_WAVES)) * np.sqrt(2 / N_WAVES)
    s = jax.random.normal(k[3], (N_WAVES,)) * 2 / np.sqrt(N_WAVES)
    return w, b, c, s


def _waves(p, w, b):
    u = scale(p)
    return jnp.cos(w @ jnp.stack([u[D], u[HRD], u[MLT], u[CON], u[TOX], .5 * u[TGH]]) + b)


def _metal_in(p, h, dirt):
    """The metal locked in an ore: hard stubborn ores tend to hold hard, high-melting metal, with
    planet-specific surprises `h`. `dirt` is poison carried over from the fuel."""
    bond = .5 * p[MLT] / 1600 + .5 * p[HRD] / 7
    melt = jnp.clip(p[MLT] * (.98 + .55 * h[0]), 190., 2500.)
    s = 22 + 330 * bond * jnp.exp(.75 * h[2]) * (.25 + .75 * melt / 1500)
    out = Stuff([0.] * N_PROPS)
    return (out.at[D].set(jnp.clip(p[D] * (1.5 + .45 * h[1]), 1600., 21000.))
            .at[STR].set(s).at[TGH].set(jnp.clip(.64 + .2 * h[3] - .7 * dirt, .15, .92))
            .at[HRD].set(jnp.clip(.6 + 4. * bond * (.3 + .7 * melt / 1400) + 1.1 * h[2], .6, 8.))
            .at[MLT].set(melt).at[IGN].set(NO_FIRE).at[CON].set(.76 + .17 * h[4])
            .at[TOX].set(jnp.clip(.55 * p[TOX] + .3 * dirt, 0., 1.)).at[TIT].set(.92))


def react_full(pa, pb, frac, process, temp, key):
    """-> (props [N_PROPS], yield 0..1 of the solid or liquid mass put in that comes out).

    pa, pb   property vectors; the result is the same with a and b swapped and frac -> 1 - frac.
    frac     mass share of A in the charge. frac = 1 means A alone (pb is then ignored).
    process  index into names.PROCESSES. temp in C is what the charge reaches (pass about 20 for cold work).
    """
    hot, air, grind, press, align, bugs, blend = [jnp.asarray(DRIVES)[process, i] for i in range(7)]
    T = jnp.where(hot > .5, jnp.clip(jnp.nan_to_num(jnp.asarray(temp, jnp.float32), nan=20.), -100., 4000.), 20.)
    fa = jnp.clip(jnp.asarray(frac, jnp.float32), 0., 1.)
    fb = 1 - fa
    pa, pb = jnp.where(fa > 1e-3, pa, pb), jnp.where(fb > 1e-3, pb, pa)
    pair = 4 * fa * fb                                        # 1 at half and half, 0 for a single stuff
    w, b, c, s = _hidden(key)
    wa, wb = _waves(pa, w, b), _waves(pb, w, b)
    luck = jnp.tanh(jnp.sum(s * wa * wb) * 1.3)               # do these two suit each other, on this planet?
    suits, spoils = jnp.maximum(luck, 0), jnp.maximum(-luck, 0)

    # --- fuel in the charge, ore giving up its metal, metal taking up carbon, acids biting ---
    def meet(p, f, q, g, wv):
        """What p (share f) becomes in the company of q (share g). -> props, share left, ash, carbon-hungry metal."""
        p, q = split(p), split(q)
        org, met, ore, stone = classes(p)
        qorg, qmet, qore, qstone = classes(q)
        have = lambda k: 1 - jnp.exp(-k * g / (f + 1e-3))    # enough of q to go round?
        h = jnp.tanh(c @ wv)
        fine = 1 - sg(p[STR], 4., .8)                         # powder: more surface, reacts sooner

        acid = sg(q[TOX], .55, .05) * (1 - qorg) * (1 - sg(q[MLT], 250., 40.))
        bite = gate(acid * have(5.), .5, .07)
        sludge = p.at[STR].set(.8).at[HRD].set(1.).at[MLT].set(p[MLT] * .8).at[TGH].set(.05).at[TOX].set(
            jnp.clip(p[TOX] + .12, 0, 1)).at[TIT].set(.08).at[D].set(p[D] * .72)
        salt = Stuff([2300., 3., .05, 1.8, 640., NO_FIRE, 0., .08, 0., .22, 0., .2])
        wild = p.at[IGN].set(165.).at[ENR].set(p[ENR] * 1.3).at[TGH].set(p[TGH] * .7)     # fibre that carries its own air
        p1 = lerp(p, sludge, bite * ore * sg(p[HRD], 1.7, .15))
        p1 = lerp(p1, salt, bite * jnp.clip(met * (1 - sg(p[HRD], 5.5, .5)) + stone * (1 - sg(p[HRD], 4., .4)), 0, 1))
        p1 = lerp(p1, wild, bite * org * sg(p[FIB], .5, .06) * sg(p[IGN], 215., 10.))

        # Reduction: a fuel strips the ore, once hot enough. Weak fuels do it badly.
        reach = sg(T, p[MLT] * .95 - 70 * fine, 22.)
        strip = ore * sg(q[ENR], 15., 3.) * qorg * have(7.)
        red = sg(strip * reach * (1 - .6 * sg(air, .45, .05)), .45, .05) * sg(strip, .05, .01)
        metal = _metal_in(p, h, qorg * q[TOX])
        runny = sg(T, metal[MLT] + 20, 25.)
        bloom = metal.at[TIT].set(.42).at[STR].set(metal[STR] * .7).at[TGH].set(metal[TGH] * .85)
        p2 = lerp(p1, lerp(bloom, metal, runny), red)

        # Carbon dissolving in hot metal: a little hardens, a lot makes it brittle and easy to melt.
        m_now = lerp(met, 1., red)
        coal = qorg * sg(q[ENR], 24., 1.5) * sg(q[MLT], 1200., 80.)
        thirst = sg(.55 * h[5] + (p2[MLT] - 1050) / 420, .25, .16)
        dose = lerp(g / (f + g + 1e-6), .065 * runny, red)
        soak = m_now * coal * thirst * sg(T, .52 * p2[MLT] + 120, 45.) * (1 - sg(p2[HRD], 6.3, .3))
        x = dose / .07
        some = soak * x * jnp.exp(1 - x)
        lots = soak * sg(dose, .17, .02)
        p3 = p2.at[STR].multiply(1 + 1.7 * some * (1 - p2[STR] / 3000) + .15 * lots)
        p3 = p3.at[HRD].add((2.5 * some + 2.3 * lots) * (1 - p2[HRD] / 10))
        p3 = p3.at[TGH].set(brittle(p2[TGH], .12 * some + .7 * lots)).at[MLT].multiply(1 - .05 * some - .2 * lots)

        # A fuel beside a hot stone or metal burns off and leaves a little ash.
        spent = org * sg(T, p[IGN] + 130, 35.) * (1 - qorg) * have(6.)
        neutral = sg(p[TOX], .55, .05) * (1 - org) * (1 - sg(p[MLT], 250., 40.)) * (1 - jnp.exp(-1.5 * g / (f + 1e-3)))
        left = f * (1 - spent) * (1 - .85 * neutral)
        return jnp.stack(p3.v), left * (1 - .4 * red), .07 * f * spent, red, spent

    # Both directions at once: each stuff is changed by the other as it was at the start.
    both, share, waves = jnp.stack([pa, pb]), jnp.stack([fa, fb]), jnp.stack([wa, wb])
    AB, (ma, mb), (asha, ashb), (reda, redb), (spa, spb) = jax.vmap(meet)(both, share, both[::-1], share[::-1], waves)
    A, B = split(AB[0]), split(AB[1])
    oa, xa, ea, na = classes(A)
    ob, xb, eb, nb = classes(B)
    rock_a, rock_b = (ea + na) * sg(A[MLT], 400., 50.), (eb + nb) * sg(B[MLT], 400., 50.)      # solid ones
    burnt_out = fa * spa + fb * spb

    # --- do they join at all? Whatever has not joined is picked apart again and only the larger part is kept ---
    lo, hi = jnp.minimum(A[MLT], B[MLT]), jnp.maximum(A[MLT], B[MLT])
    fused = sg(T, lo + .3 * (hi - lo) + 20, 25.) * (xa * xb + rock_a * rock_b)
    runs = lambda p: sg(T, p[MLT] + 20, 25.)
    #   things that stick: tar and wet clay, or stone and metal once they run
    sticky = lambda p, o: (1 - sg(p[FIB], .3, .05)) * (1 - sg(p[FOO], .02, .005)) * jnp.maximum(
        sg(p[TGH], .24, .03) * (1 - sg(p[HRD], 1.55, .12)) * sg(p[HRD], .1, .02), runs(p) * (1 - o))
    sta, stb = sticky(A, oa), sticky(B, ob)
    #   a fibre binds in what sticks to it, unless it melts itself. Oil only soaks into plant fibre, it sets nothing
    firm = lambda p: sg(p[MLT], 50., 5.)
    binds = lambda p, o, st, q: sg(p[FIB], .4, .05) * (1 - runs(p) * (1 - o)) * st * jnp.maximum(firm(q), o)
    in_b, in_a = binds(A, oa, stb, B), binds(B, ob, sta, A)
    held = blend * jnp.maximum(in_b, in_a)
    firm = (in_b * firm(B) + in_a * firm(A) + 1e-6) / (in_b + in_a + 1e-6)
    #   hard grit frozen into a larger share of metal; softer slag just floats off
    gritty = jnp.maximum(xa * rock_b * sg(B[HRD], 6.2, .3) * runs(A) * sg(ma, mb + .06, .01),
                         xb * rock_a * sg(A[HRD], 6.2, .3) * runs(B) * sg(mb, ma + .06, .01))
    #   fuels run together, char together, or are pressed together with tar
    liquid_a, liquid_b = 1 - sg(A[MLT], 60., 20.), 1 - sg(B[MLT], 60., 20.)
    char2 = sg(T, jnp.maximum(A[IGN], B[IGN]) + 70, 25.)
    stewed = oa * ob * jnp.maximum(jnp.maximum(liquid_a * liquid_b, char2), press * jnp.maximum(sta, stb))
    joined = jnp.clip(jnp.maximum(jnp.maximum(fused, held), jnp.maximum(gritty, stewed)), 0, 1)
    joined = gate(joined, .5, .07)
    salty = lambda p, n: n * sg(p[MLT], 450., 40.) * (1 - sg(p[MLT], 1000., 30.)) * (1 - sg(p[TOX], .3, .04))
    cure = jnp.clip(6 * (fb * salty(B, nb) * sg(A[FOO], .02, .005) + fa * salty(A, na) * sg(B[FOO], .02, .005)), 0, 1)

    more_a = sg(ma, mb, .004)
    ma, mb = ma * lerp(more_a, 1., joined), mb * lerp(1 - more_a, 1., joined)
    ash_p = Stuff([700., .6, .05, .8, 760., NO_FIRE, 0., .05, 0., .12, 0., .06])
    mash = (asha + ashb) * sg(T, 790., 25.)
    mash = mash * (ma * rock_a * (1 - reda) + mb * rock_b * (1 - redb)) / (ma + mb + 1e-6)
    mass = ma + mb + mash + 1e-6
    ga, gb, gs = ma / mass, mb / mass, mash / mass

    # --- blending ---
    mean = Stuff(ga * x + gb * y + gs * z for x, y, z in zip(A.v, B.v, ash_p.v))
    geo = jnp.exp(ga * jnp.log(jnp.maximum(A[STR], .05)) + gb * jnp.log(jnp.maximum(B[STR], .05)))
    ig = (ga * A[ENR] * A[IGN] + gb * B[ENR] * B[IGN]) / (ga * A[ENR] + gb * B[ENR] + 1e-6)
    m = mean.at[D].set(1 / (ga / A[D] + gb / B[D] + gs / ash_p[D])).at[STR].set(geo).at[IGN].set(ig)
    two = 4 * ga * gb
    metals, rocks = xa * xb, rock_a * rock_b
    ua, ub = scale(A), scale(B)
    pick = jnp.array([D, HRD, MLT, CON, TOX, TGH])
    far = jnp.sqrt(jnp.sum((ua - ub)[pick] ** 2) + 1e-9)
    spark = far / .3 * jnp.exp(1 - far / .3)                 # best between cousins, not twins or strangers

    #   ash and mineral partners lower the melting point, unless the pair locks into a stubborn compound
    flux = rocks * (.30 * two * spark * (.5 - luck))
    dip = metals * .22 * two * spark * (.45 - luck)
    m = m.at[MLT].multiply(1 - flux - dip - 1.1 * gs * (1 - gs) * (rock_a * ga + rock_b * gb) * (1 - .5 * reda - .5 * redb))
    #   alloys: atoms of different size jam each other
    jam = metals * two * spark * fused * blend
    room = 1 - sg(m[HRD], 7.6, .4)
    m = m.at[STR].multiply(1 + jam * (.35 + 2. * suits - .3 * spoils) * (1 - m[STR] / 3000) * room)
    m = m.at[HRD].add(jam * (.7 + 2.2 * suits + 1.0 * spoils) * (1 - m[HRD] / 10) * room)
    m = m.at[TGH].set(brittle(m[TGH], jam * (.12 + .15 * suits + .75 * spoils))).at[CON].set(
        jnp.maximum(m[CON] * (1 - .28 * jam), jnp.minimum(m[CON], .58)))
    #   mineral compounds
    m = m.at[HRD].add(rocks * two * fused * spark * 2. * suits * (1 - m[HRD] / 10))
    #   fibres in a matrix
    held = jnp.clip(two * held, 0, 1)
    sfib = jnp.where(A[FIB] > B[FIB], A[STR], B[STR])
    m = m.at[STR].set(lerp(m[STR], .62 * sfib * (1 - .45 * sg(sfib, 260., 40.)) + 14 * firm, held)).at[TGH].add(held * .5 * (1 - m[TGH]))
    m = m.at[TIT].set(lerp(m[TIT], jnp.maximum(A[TIT], B[TIT]), held)).at[FIB].multiply(1 - .55 * held).at[
        CON].set(lerp(m[CON], jnp.minimum(A[CON], B[CON]), held))       # metal wire in stone is not ore
    #   grit in metal
    gritty = two * gritty
    m = m.at[HRD].set(lerp(m[HRD], .85 * jnp.maximum(A[HRD], B[HRD]), gritty)).at[TGH].set(
        lerp(m[TGH], .8 * jnp.maximum(A[TGH], B[TGH]), gritty)).at[STR].set(
        lerp(m[STR], .9 * jnp.maximum(A[STR], B[STR]), gritty)).at[CON].set(lerp(m[CON], jnp.maximum(A[CON], B[CON]) * .85 + .05, jnp.sqrt(gritty + 1e-6)))
    #   salt draws the rot out of food
    m = m.at[TOX].multiply(1 - .8 * cure)

    # --- what the process then does to the charge as a whole ---
    org, met, ore, stone = classes(m)
    rock = ore + stone
    # grinding: brittle things fall to powder, tough ones only dent
    dust = grind * (1 - sg(m[TGH], .45, .06)) * sg(m[HRD], .5, .1)
    m = m.at[FOO].multiply(1 + .35 * dust * sg(m[HRD], .8, .08) * sg(m[STR], .5, .1))
    m = m.at[CON].multiply(1 + .15 * dust * ore * sg(m[STR], 4., .8))
    m = m.at[D].multiply(1 - .35 * dust * sg(m[STR], 3., .6)).at[STR].set(lerp(m[STR], .4 + .1 * m[HRD], dust))
    m = m.at[TGH].multiply(1 - .75 * dust * rock).at[TIT].set(lerp(m[TIT], .05, dust))
    m = m.at[HRD].multiply(1 - .85 * dust * org)

    # ferments: warm and slow. Sweet food turns to drink, woody stuff rots down to its fibre
    brew = bugs * sg(T, 8., 1.5) * (1 - sg(T, 46., 1.5)) * org * sg(m[MLT], 150., 20.) * (1 - sg(m[MLT], 700., 40.))
    sweet = brew * sg(m[FOO], .05, .008) * (1 - sg(m[FIB], .2, .02))
    woody = brew * (1 - sg(m[FOO], .02, .005)) * sg(m[FIB], .2, .03) * sg(m[HRD], .9, .08)
    drink = m.at[D].set(1000.).at[STR].set(.05).at[TGH].set(.5).at[HRD].set(0.).at[MLT].set(-4.).at[IGN].set(
        370.).at[ENR].set(9.).at[TOX].set(.06).at[TIT].set(.3).at[FOO].multiply(1.08)
    pulp = m.at[FIB].set(lerp(m[FIB], .95, .65)).at[STR].multiply(.45).at[HRD].multiply(.3).at[TGH].set(.5).at[
        TIT].multiply(.4).at[D].multiply(.6)
    m = lerp(lerp(m, drink, sweet), pulp, woody)

    # spinning and drawing out
    thread = align * (1 - met) * sg(m[FIB], .45, .05) * (1 - sg(T, m[IGN] - 60, 20.) * org)
    line = 185 * m[FIB] * (.5 + m[TGH])
    m = m.at[STR].set(lerp(m[STR], line * (1 - org) * .8 + line * org + .25 * m[STR], thread * (1 - sg(m[STR], .8 * line, .06 * line))))
    m = m.at[TGH].set(lerp(m[TGH], .85, thread)).at[FIB].set(lerp(m[FIB], .95, .8 * thread)).at[D].set(
        lerp(m[D], jnp.maximum(m[D], 650.), thread))
    draw = align * (met * sg(m[TGH], .42, .015) + stone * sg(T, m[MLT] + 20, 25.) * sg(m[MLT], 780., 40.)) * (1 - sg(m[FIB], .4, .05))
    form = worked(m, met)
    m = m.at[STR].multiply(1 + .7 * draw * stone).at[FIB].set(lerp(m[FIB], .88, draw)).at[TIT].set(lerp(m[TIT], .1, draw)).at[
        TGH].set(lerp(m[TGH], jnp.maximum(m[TGH], .8), draw)).at[D].multiply(1 - .55 * draw * stone)

    # cooking
    cook = sg(T, 85., 5.) * org * sg(m[FOO], .02, .005) * sg(m[MLT], 100., 20.) * (1 - sg(m[MLT], 405., 12.))
    m = m.at[FOO].multiply(1 + .22 * cook).at[TOX].multiply(1 - .85 * cook)
    m = m.at[HRD].multiply(1 - .5 * cook).at[MLT].set(lerp(m[MLT], 480., cook))

    # airless fire drives off what is not carbon; with air, or far too hot, the carbon goes too
    liquid = org * (1 - sg(m[MLT], 120., 20.))
    vapour = liquid * sg(T, 70., 6.) * (1 - sg(T, m[IGN] + 365, 15.)) * (1 - sg(air, .45, .05)) * (1 - sg(m[ENR], 41., 1.)) * (1 - press)
    light = m.at[ENR].set(lerp(m[ENR], 48., .5)).at[IGN].set(95.).at[D].set(800.).at[MLT].set(-90.).at[
        TOX].multiply(.6).at[FOO].multiply(.1).at[HRD].set(0.).at[STR].set(.05)
    raw = org * (1 - sg(m[MLT], 3000., 60.))
    char = raw * sg(T, m[IGN] + 70 + 295 * liquid, 8.)
    coke = m.at[D].set(lerp(620., .75 * m[D] + 200., sg(m[MLT], 1200., 100.))).at[STR].set(lerp(m[STR], 7., .75)).at[TGH].set(.09)
    coke = coke.at[HRD].set(2.).at[MLT].set(3400.).at[IGN].set(jnp.clip(m[IGN] + 90, 330., 640.)).at[
        ENR].set(jnp.minimum(29. + .08 * m[ENR], 1.9 * m[ENR])).at[CON].set(.3).at[FIB].multiply(.12).at[TOX].multiply(
        .25).at[FOO].set(0.).at[TIT].set(.12)
    ashen = org * sg(T, m[IGN] + 260 + 1750 * (.6 - air), 6.)
    grey = ash_p.at[TOX].set(.1 + .6 * m[TOX]).at[MLT].set(720 + 600 * jnp.clip(m[TOX], 0, .5))
    m = lerp(lerp(lerp(m, light, vapour), coke, char * (1 - vapour)), grey, ashen)

    # stones: poison smokes off, powders and clays bake solid, everything past melting sets as glass or slag
    m = m.at[TOX].multiply(1 - .7 * rock * sg(T, .55 * m[MLT] + 100, 40.) * sg(m[MLT], 500., 40.))
    T2 = T + 90 * press
    molten = rock * sg(T2, m[MLT] + 15, 22.)
    glassy = molten * sg(m[MLT], 930., 15.)
    weak = 1 - sg(m[STR], 5., .9)
    plastic = sg(m[TGH], .22, .03)
    bake = rock * weak * sg(T2, m[MLT] * lerp(.80, .58, plastic), 28.) * (1 - molten) * sg(m[MLT], 700., 40.)
    hard = jnp.maximum(m[HRD], 4.6 + .22 * m[HRD] + .5 * press + .8 * suits * pair)
    pot = m.at[STR].set(24 + 9 * hard + 45 * press).at[HRD].set(hard).at[TGH].set(.11 + .1 * plastic + .05 * press).at[
        TIT].set(.62 + .12 * plastic + .16 * press).at[D].multiply(1.22).at[MLT].multiply(1.06).at[CON].multiply(.9)
    glass = m.at[STR].set(lerp(m[STR], 48., .8)).at[TGH].set(.04).at[HRD].set(lerp(m[HRD], 6., .7)).at[
        TIT].set(.94).at[CON].multiply(1 - .62 * ore).at[TOX].multiply(.6).at[FIB].multiply(.05).at[D].set(lerp(m[D], jnp.maximum(m[D], 2300.), .8))
    m = lerp(lerp(m, pot, bake), glass, glassy * (1 - draw))
    pores = jnp.clip(1.6 * burnt_out, 0, 1) * bake * (1 - press)
    m = m.at[D].multiply(1 - .5 * pores).at[CON].multiply(1 - .55 * pores).at[STR].multiply(1 - .45 * pores).at[
        TIT].multiply(1 - .7 * pores).at[TGH].add(.06 * pores)

    # metals: cast solid, soften when annealed, close up when forged, rust away in an open blaze
    cast = met * sg(T, m[MLT] + 20, 25.)
    spongy = 1 - sg(m[TIT], .68, .04)
    wire = met * sg(m[FIB], .4, .05)
    forge = met * press * (1 - wire) * sg(m[TGH], .25, .04) * spongy * sg(T, .3 * m[MLT], 60.)
    m = m.at[TGH].add(.5 * forge * (.95 - m[TGH])).at[TIT].set(lerp(m[TIT], .92, jnp.maximum(cast, forge) * (1 - draw))).at[
        FIB].multiply(1 - .97 * cast * (1 - draw))                      # melting undoes drawing
    m = m.at[STR].multiply(worked(m, met) / form)
    soft = met * sg(T, .45 * m[MLT], 40.) * (1 - cast) * (1 - pair) * (1 - sg(m[TGH], .5, .04)) * (1 - press)
    m = m.at[TGH].add(soft * .5 * (.6 - m[TGH])).at[STR].multiply(1 - .15 * soft).at[HRD].multiply(1 - .12 * soft)
    was = [p[STR] / worked(p, classes(p)[1]) for p in (pa, pb)]
    limit = worked(m, met) * jnp.maximum(metal_limit(m[HRD]), jnp.maximum(*was))
    m = m.at[STR].set(lerp(m[STR], jnp.minimum(m[STR], limit), met))
    rust = gate(met * sg(air, .45, .03) * sg(T, .6 * m[MLT] + 260, 40.), .5, .07)
    scaly = m.at[D].multiply(.68).at[STR].set(9.).at[TGH].set(.06).at[HRD].set(lerp(m[HRD], 5., .5)).at[MLT].set(
        jnp.clip(m[MLT] * .8 + 350, 600., 2600.)).at[CON].set(.11).at[TIT].set(.12).at[FIB].multiply(.1)      # scale: too far gone to smelt back
    m = lerp(m, scaly, rust)

    # pressing: loose things pack, and gain by how much closer they get, so a packed thing gains nothing more
    pack = press * sg(m[HRD], .02, .01) * (1 - sg(m[TIT], .42, .03)) * (1 - met)
    snug = jnp.maximum(m[TIT], lerp(.34, .62, org * sg(m[FIB], .25, .04)))
    closer = pack * (snug - m[TIT])
    m = m.at[TIT].add(closer).at[D].multiply(1 + .87 * closer * (1 - sg(m[D], 1800., 300.))).at[
        STR].multiply(1 + .96 * closer).at[TGH].add(.23 * closer * org)

    # Ore only comes from ore. Metal half eaten, half burnt or lost in slag must not smelt into some other metal.
    had = jnp.maximum(classes(pa)[2], classes(pb)[2])
    m = m.at[CON].set(lerp(m[CON], jnp.minimum(m[CON], .12), gate(classes(m)[2] - had, .25, .06)))

    # --- tidy ---
    burns = m[ENR] > 1.
    m = m.at[ENR].set(jnp.where(burns, m[ENR], 0.)).at[IGN].set(jnp.where(burns, jnp.clip(m[IGN], 60., 900.), NO_FIRE))
    m = m.at[FOO].set(jnp.where(m[FOO] > .004, m[FOO], 0.)).at[MLT].min(3500.)
    m = jnp.clip(jnp.nan_to_num(jnp.stack([jnp.asarray(x, jnp.float32) for x in m.v])), LO, HI)
    out = mass * (1 - .3 * vapour) * (1 - char * (1 - vapour) * (.2 + .5 * sg(pa[FIB] * fa + pb[FIB] * fb, .15, .03))) * (
        1 - .95 * ashen)
    # Heat may drive off what does not burn, but what is left never holds more fire than went in.
    fire_in = fa * pa[ENR] + fb * pb[ENR]
    out = jnp.minimum(out, jnp.where(m[ENR] > 0, fire_in / jnp.maximum(m[ENR], 1.), 1.))
    return m, jnp.clip(jnp.nan_to_num(out), 0., 1.)


def react(pa, pb, frac, process, temp, key):
    """Properties of what comes out. See `react_full`."""
    return react_full(pa, pb, frac, process, temp, key)[0]


def material_yield(pa, pb, frac, process, temp, key):
    """Share of the mass put in that comes out as product."""
    return react_full(pa, pb, frac, process, temp, key)[1]
