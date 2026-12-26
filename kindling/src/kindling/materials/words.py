"""Plain words and colours for materials, read off their properties."""
import jax.numpy as jnp
import numpy as np
from ..core.names import P
from .law import CON, D, ENR, FIB, FOO, HRD, IGN, MLT, STR, TGH, TIT, TOX, classes, lerp, sg


def material_kind(props) -> str:
    """The noun: what someone would call this sort of stuff."""
    p = np.asarray(props, float)
    org, met, ore, stone = [float(x) for x in classes(p)]
    if org > .5:
        if p[MLT] < 60:
            return "drink" if p[FOO] > .02 else "spirit" if p[IGN] < 130 else "oil" if p[TIT] > .15 else "liquid fuel"
        if p[FOO] > .02:
            return "meal" if p[HRD] < .35 and p[FIB] < .1 else "meat" if p[FIB] >= .1 else "grain"
        if p[ENR] < 12 and p[D] > 700 and p[TGH] > .25 and .1 < p[FIB] < .6:
            return "straw-bound clay"
        if p[FIB] > .5:
            return "cord" if p[STR] > 60 else "cloth" if p[TIT] > .3 else "fibre"
        if p[FIB] > .15:
            if p[MLT] < 360:
                return "tarred cloth"                # fibre soaked in something that melts sooner
            return "timber" if p[STR] > 15 else "pulp"
        if p[MLT] > 3000:
            return "coal"
        return "burnable dust" if p[STR] < 3 else "burnable rock"
    if met > .5:
        return "wire" if p[FIB] > .5 else "metal"
    if p[MLT] < 60:
        return "acid" if p[TOX] > .5 else "liquid"
    if p[STR] < 6:
        if p[TGH] > .2:
            return "clay"
        return "ore powder" if ore > .5 else "ash" if p[D] < 950 and p[TOX] < .5 else "salt" if 500 < p[MLT] < 950 and p[TOX] < .5 else "powder"
    if p[TGH] > .3 and (p[STR] > 150 or p[STR] > 6 and .12 < p[FIB] < .5):
        return "composite"
    if p[FIB] > .4:
        return "mineral fibre"
    if p[TIT] > .7 and p[TGH] < .08:
        return "glass" if ore < .5 else "slag glass"
    if ore > .5:
        return "ore"
    if p[TIT] > .55:
        return "fired ceramic"
    if p[MLT] < 950 and p[HRD] < 3.2:
        return "salt"
    return "stone"


def _pick(x, table, default=""):
    for limit, word in table:
        if x < limit:
            return word
    return default


def describe_material(props) -> str:
    """Such as "a soft heavy metal that melts easily". Says only what the numbers support."""
    p = np.asarray(props, float)
    kind = material_kind(p)
    liquid = p[MLT] < 20
    rock_like = kind not in ("metal", "wire")
    adj, tail = [], []
    if p[TOX] > .3:
        adj.append("deadly" if p[TOX] > .7 else "poisonous")
    if not liquid and p[ENR] < 1 and p[STR] > 6:
        adj.append(_pick(p[HRD], [(2., "very soft"), (3.5, "soft"), (5.5, ""), (7.5, "hard")], "extremely hard"))
    if rock_like and p[TGH] < .08 and p[STR] > 6 and "glass" not in kind:
        adj.append("brittle")
    if kind in ("metal", "wire", "timber", "cord", "stone", "fired ceramic"):
        adj.append("tough" if p[TGH] > .7 else "brittle" if p[TGH] < (.3 if not rock_like else .08) and "brittle" not in adj else "")
    if kind in ("metal", "wire"):
        adj.append(_pick(p[D], [(4200, "light"), (9000, "")], "heavy"))
    elif p[ENR] < 1 and p[STR] > 0:
        adj.append(_pick(p[D], [(1500, "light"), (4500, "")], "heavy"))
    if p[FOO] > .02 and 440 < p[MLT] < 700:
        adj.append("cooked")
    if kind == "coal":
        adj.append("dirty" if p[TOX] > .1 else "clean")
    adj = [a for a in adj if a][:3]

    if p[ENR] > 1:
        if p[ENR] > 41:
            tail.append("burns fiercely")
        elif p[ENR] > 27:
            tail.append("burns very hot")
        elif p[ENR] > 21:
            tail.append("burns hot")
        elif p[ENR] < (21 if kind == "coal" else 10) and p[FOO] < .02:
            tail.append("burns feebly")
        if p[IGN] < 200:
            tail.append("catches fire at a touch")
        if p[FOO] > .02:
            tail.append("feeds people well" if p[FOO] > .28 else "feeds people")
        if p[FIB] > .5 and p[STR] > 60:
            tail.append("bears a great pull" if p[STR] > 130 else "bears a good pull")
        if not liquid and p[TIT] > .5 and p[FOO] < .02:
            tail.append("keeps water out")
        if liquid and p[ENR] < 27 and p[FOO] < .02 and p[IGN] >= 200:
            tail.append("burns")
    else:
        if p[STR] > 900:
            tail.append("carries enormous loads")
        elif p[STR] > 380:
            tail.append("is very strong")
        if liquid:
            if p[TOX] > .5:
                tail.append("eats into soft stone and metal")
        elif p[MLT] < 500:
            tail.append("melts over a campfire")
        elif p[MLT] < 1000:
            tail.append("melts easily")
        elif p[MLT] > 1850:
            tail.append("shrugs off the hottest fires" if p[MLT] > 2300 else "barely melts")
        if kind in ("ore", "ore powder"):
            tail.append("hides metal")
        if kind == "clay":
            tail.append("hardens in a fire")
        if p[TIT] > .6 and rock_like and not liquid:
            tail.append("holds water")
        if kind == "metal" and p[TIT] < .6:
            tail.append("is full of holes")
        if p[D] < 1500 and kind != "ash" and rock_like and p[CON] < .05 and p[STR] > 3:
            tail.append("keeps heat in")
    head = " ".join([*adj, kind])
    mass_noun = kind in ("glass", "slag glass", "timber", "straw-bound clay", "tarred cloth", "grain", "meat", "burnable dust", "pulp", "cloth", "fibre", "coal", "cord", "wire",
                         "mineral fibre", "ore powder", "ash", "drink", "spirit", "oil", "liquid fuel")
    text = head if mass_noun else ("an " if head[0] in "aeiou" else "a ") + head
    if tail:
        text += " that " + (" and ".join(tail[:2]))
    return text


def material_color(props):
    """Linear RGB 0..1, [..., 3], from properties [..., 12]. Smooth, so close stuffs look alike."""
    p = jnp.asarray(props)
    org, met, ore, stone = classes(p)
    v = lambda *c: jnp.asarray(c, jnp.float32)
    mix = lambda a, b, t: lerp(a, b, jnp.clip(t, 0, 1)[..., None])
    wave = lambda x: .5 + .5 * jnp.sin(x)
    dens, melt, hard = jnp.log(p[..., D]), p[..., MLT] / 1000, p[..., HRD]

    # Stone: pale to dark grey with warm or cool lean. Clays are ochre and fire to brick red; tight glass goes green-blue.
    cool = wave(9 * dens + 1.3 * hard)
    rock = mix(v(.42, .36, .27), v(.27, .31, .36), cool) * lerp(.75, 1.25, wave(5 * melt + 2 * hard))[..., None]
    rock = mix(rock, v(.36, .20, .085), sg(p[..., TGH], .22, .03) * (1 - sg(hard, 2.4, .3)))
    rock = mix(rock, v(.40, .115, .05), sg(p[..., TIT], .56, .05) * sg(p[..., TGH], .1, .015) * sg(hard, 4.2, .3) * .85)
    rock = mix(rock, mix(v(.16, .36, .30), v(.20, .32, .44), cool), sg(p[..., TIT], .75, .04) * (1 - sg(p[..., TGH], .08, .01)) * .8)
    rock = mix(rock, v(.78, .77, .72), (1 - sg(p[..., MLT], 930., 40.)) * sg(p[..., MLT], 400., 50.) * (1 - sg(p[..., TOX], .3, .05)) * .8)
    # Ore: strongly coloured, hue from weight and melting point.
    hue = 2 * jnp.pi * wave(2.6 * melt + 2.2 * dens)[..., None]
    earth = .22 + .20 * jnp.sin(hue + v(0., -1.9, -3.4))
    # Metal: bright, silver unless it conducts very well and is not hard, then copper to gold.
    warm = sg(p[..., CON], .84, .03) * (1 - sg(hard, 4.5, .6))
    shine = mix(v(.56, .57, .58), mix(v(.75, .33, .18), v(.83, .60, .20), wave(4 * dens)), warm)
    shine = mix(shine, v(.30, .33, .38), sg(hard, 5.5, .8) * .7)
    # Burnables: straw and wood browns, black when mostly carbon, dark amber when liquid, red for flesh.
    plant = mix(v(.24, .13, .055), v(.55, .44, .22), jnp.maximum(sg(p[..., FIB], .6, .08), sg(p[..., FOO], .2, .02)))
    flesh = sg(p[..., FOO], .04, .01) * (1 - sg(p[..., FOO], .21, .01)) * sg(p[..., MLT], 150., 20.)
    plant = mix(plant, v(.42, .10, .075), flesh)
    plant = mix(plant, v(.015, .015, .018), sg(p[..., MLT], 1500., 120.))
    plant = mix(plant, v(.10, .055, .02), (1 - sg(p[..., MLT], 100., 20.)) * sg(p[..., IGN], 150., 15.))
    plant = mix(plant, v(.62, .52, .25), (1 - sg(p[..., MLT], 100., 20.)) * (1 - sg(p[..., IGN], 150., 15.)))
    out = org[..., None] * plant + met[..., None] * shine + ore[..., None] * earth + stone[..., None] * rock
    # Poison shows as a sickly yellow-green.
    out = mix(out, v(.42, .46, .06), .55 * sg(p[..., TOX], .5, .1) * (1 - met))
    return jnp.clip(out, 0.004, .95)
