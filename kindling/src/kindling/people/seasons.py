"""What people expect of the year to come, from the weather they have lived through.

A place remembers how warm each sixteenth of its climate year was the last time round (`learn.lead["calendar"]`, kept by
`lead`). The first people have lived on their planet for generations and know its seasons, even where one lasts for years;
people who found a new place bring the old one's memory along, allowing for the sun: seasons fade towards the equator and
are the other way round beyond it. What they thought wrongly they find out by living there. Where nothing is remembered they
can only see where things are going: it has been getting colder for a year.
"""
import jax.numpy as jnp

from ..core import config as K

BINS = 16
UNLIVED = -999.
AHEAD = (6.5, 19.5, 32.5, 45.5, 65., 91.)      # weeks: how far people think ahead, quarter by quarter, then half-years
STEEPEST = 30.                       # C: nobody expects a change greater than this within a year


def year_weeks(w):
    return jnp.maximum(K.STEPS_PER_YEAR * w.causes.year_scale, 1.)


def part(w, weeks=0.):
    """Which sixteenth of the climate year it will be some weeks from now."""
    return jnp.floor(jnp.mod((w.step + weeks) / year_weeks(w), 1.) * BINS).astype(jnp.int32) % BINS


def memory(w):
    """[S, BINS], or None in a world without leaders."""
    return w.learn.lead.get("calendar") if isinstance(w.learn.lead, dict) else None


def known(cal):
    return cal > UNLIVED + 1


def trend(w, cal):
    """[S] C a week the weather has been changing here lately, and [S] over how many weeks that has been seen."""
    long_ = year_weeks(w) / BINS
    now, into = part(w), jnp.mod(w.step, long_)
    temp = w.sky.temp[jnp.clip(w.sites.cell, 0)]
    one, two = cal[:, (now - 1) % BINS], cal[:, (now - 2) % BINS]             # as those parts of the year ended
    seen = jnp.where(known(two), into + long_, jnp.where(known(one) & (into > 8), into, 0.))
    then = jnp.where(known(two), two, jnp.where(known(one), one, temp))
    return jnp.where(seen > 0, (temp - then) / jnp.maximum(seen, 1.), 0.), seen


def ahead(w, cal, weeks):
    """[S, len(weeks)] C by which people expect it to be warmer or colder so many weeks from now than this week."""
    temp = w.sky.temp[jnp.clip(w.sites.cell, 0)]
    rate, seen = trend(w, cal)
    def at(k):
        p = part(w, k)
        was = cal[:, p]
        return jnp.where(known(was) & (p != part(w)), was - temp, rate * jnp.minimum(k, seen))
    x = jnp.stack([at(k) for k in weeks], 1)
    return jnp.where(w.sites.alive[:, None], jnp.clip(jnp.nan_to_num(x), -STEEPEST, STEEPEST), 0.)


def outlook(w):
    """[S, 6] C, for each of AHEAD; nothing expected where nothing is remembered."""
    cal = memory(w)
    return jnp.zeros((w.sites.alive.shape[0], len(AHEAD))) if cal is None else ahead(w, cal, AHEAD)


def remember(w, cal):
    """[S, BINS] with this week's weather added."""
    t, p = jnp.nan_to_num(w.sky.temp[jnp.clip(w.sites.cell, 0)]), part(w)
    was = cal[:, p]
    return cal.at[:, p].set(jnp.where(known(was), was + .3 * (t - was), t))


def fade(lat, home_lat):
    """How strongly the seasons are felt at `lat`, against home: they go with the sine of the latitude, sign and all."""
    s = jnp.sin(home_lat)
    return jnp.clip(jnp.sin(lat) / jnp.where(s < 0, jnp.minimum(s, -.15), jnp.maximum(s, .15)), -2, 2)


def lore(w, seasons, start):
    """[S, BINS] what the first people know, from the mean warmth of the 13 parts of a year [C, 13] that `nature` saw before they
    came; the first part begins `start` weeks from now (it may lie in the past)."""
    c = jnp.clip(w.sites.cell, 0)
    x = jnp.mod(((jnp.arange(BINS) + .5) / BINS - (w.step + start) / year_weeks(w)) * 13 - .5, 13)
    i, f = jnp.floor(x).astype(jnp.int32) % 13, x - jnp.floor(x)
    cal = seasons[c][:, i] * (1 - f) + seasons[c][:, (i + 1) % 13] * f
    return cal + (w.sky.temp[c] - cal[:, part(w, -1)])[:, None]


def carry(w, g, cal, new, old_row, old_cell):
    """Memory of the `new` [S] places: that of the place their people came from (`old_row`, -1 unknown), fitted to this week's
    warmth and to the sun here."""
    lat, c = jnp.asarray(g.lat), jnp.clip(w.sites.cell, 0)
    t = jnp.nan_to_num(w.sky.temp[jnp.clip(w.sites.cell, 0)])
    from_ = cal[jnp.clip(old_row, 0)]
    last = from_[:, part(w, -1)]
    ok = (old_row >= 0) & known(last)
    brought = jnp.where(ok[:, None] & known(from_), t[:, None] + (from_ - last[:, None]) * fade(lat[c], lat[jnp.clip(old_cell, 0)])[:, None], UNLIVED)
    return jnp.where(new[:, None], brought, cal)
