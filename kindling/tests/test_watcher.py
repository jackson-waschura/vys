import json
import random
import numpy as np
from kindling import watcher
from kindling.core import config as K
from kindling.core.names import EV, EVENTS
from kindling.history.book import Book
from kindling.history.observe import SITE_FIELDS
from kindling.watcher import links, words
from kindling.watcher.stories import COL
from kindling.watcher.chronicle import Chronicle, chronicle

CFG = K.Cfg(8, 64, 8, 8, 8, 4)


# --- telling and ranking ----------------------------------------------------------------------------------------------

def book():
    b = Book(5, CFG, describe=watcher.describe_event)
    for u in range(4):
        b.add_site(u, [0, 1, 100, 200][u], 0, .1 * u)
    b.present = {0, 1, 2, 3}
    for u in range(10, 20):
        b.add_person(u, -52 * 30, -1, u % 4, .3, [.6, 0, 0, 0, -.7, 0, 0, 0], 0)
    return b


def say(b, step, *rows):
    """Feed rows (kind, cell, a, b, mag) of one step through the same calls the recorder makes; returns the new events."""
    n, col = len(b.events), lambda i: np.array([[EV[r[0]] if i == 0 else r[i] for r in rows]])
    b.notes({"step": np.array([step]), "n": np.array([len(rows)]), "kind": col(0), "cell": col(1), "a": col(2), "b": col(3), "mag": col(4),
             "who": {"i": np.full((1, 0, 4), -1)}, "new": {"id": np.full((1, 0), -1)}}, 1)
    b._publish_events(step // 13 + 1, 0)
    return b.events[n:]


def test_every_kind_has_words_and_a_score():
    b = book()
    for k in EVENTS[1:]:
        for a, c, cell in ((10, 11, 1), (1, 2, 1), (-1, -1, 100), (0, -1, -1)):
            b.buried.clear()                              # so that a leader may die four times here
            e, = say(b, 60, (k, cell, a, c, .5))
            assert e["title"] and e["text"].startswith("Year 2. ") and 0 <= e["score"] <= 1, e
            assert "None" not in e["text"] and "nan" not in e["text"].lower() and "  " not in e["text"], e
    assert "describe_event" not in b.warned


def test_words_name_who_left_whom():
    b = book()
    e, = say(b, 60, ("split", 1, 10, 11, .3))            # lead: a = the top they leave, b = who leaves
    assert e["title"] == f"{b.person(11)} breaks with {b.person(10)}"


def test_first_famine_outranks_the_hundredth():
    b = book()
    rng = random.Random(1)
    first, = say(b, 100, ("famine", 0, 0, -1, .2))
    for i in range(100):
        last = say(b, 200 + 60 * i, ("famine", [0, 1, 100][i % 3], i % 3, -1, rng.uniform(.1, .5)))[0]
    assert first["score"] > 2 * last["score"]
    worst, = say(b, 6300, ("famine", 0, 0, -1, .9))
    assert last["score"] < worst["score"]                 # but a record still stands out
    rare, = say(b, 6310, ("conquest", 0, 10, 11, .4))
    assert rare["score"] > worst["score"]


def test_ranking_uses_only_the_past_and_survives_a_restart():
    b = book()
    rng = random.Random(2)
    rows = [(13 * i, (k := rng.choice(["fire", "famine", "leader_dies", "quake"]), rng.choice([0, 1, 100]),
                      -1 if k in ("fire", "quake") else i + 100 if k == "leader_dies" else rng.randrange(3), 1 if k == "leader_dies" else -1, rng.random())) for i in range(60)]
    for s, r in rows[:40]:
        say(b, s, r)
    before = json.dumps(b.events)
    again = book()
    again.events = [dict(e) for e in b.events]            # as Book.load leaves it
    for s, r in rows[40:]:
        assert say(b, s, r)[0]["score"] == say(again, s, r)[0]["score"]
    assert json.dumps(b.events[:40]) == before
    assert chronicle(b).kinds["fire"].n == chronicle(again).kinds["fire"].n


def test_people_touched_count():
    c = Chronicle(cfg=CFG)
    e = {"kind": "famine", "step": 9, "cell": 0, "a": 0, "b": -1, "mag": .3, "site_uid": 0, "design": -1}
    assert c.score(e, {0: 300, 1: 100}) > c.score(e, {0: 10, 1: 390})


# --- plain words, folding and stories -----------------------------------------------------------------------------------

def design(i, step, amount, maker=10, source="hand", parent=(), what="hand spinner", effect=7, parts=4):
    eff = [[0.] * 8 for _ in range(8)]
    eff[0][effect] = amount
    return {"id": i, "name": f"machine {i}", "what": what, "text": "", "step": step, "site_uid": 0, "maker_uid": maker, "parent": list(parent),
            "effect": eff, "temp": [0.] * 8, "part": [1] * parts, "mat": [4] * parts, "source": source, "mass": {}, "crew": 1.}


def test_amounts_are_ones_people_can_picture():
    assert [words.weight(x) for x in (.0036, .0000054, .054, 1.4, 2300, 0)] == ["3.6 kg", "5.4 g", "54 kg", "1.4 t", "2,300 t", "0 g"]
    assert [words.ordinal(n) for n in (2, 11, 12, 13, 21, 50, 103)] == ["second", "11th", "12th", "13th", "21st", "50th", "103rd"]
    from kindling.economy import needs
    assert np.allclose(words.HANDS, needs.UNIT)


def full(people=(200, 150, 100, 60), **kw):
    b = book()
    b.teller = watcher.Teller()
    b.pop = dict(enumerate(people))
    return b


def test_small_events_are_counted_but_not_told():
    b = full()
    b.designs[2] = design(2, 90, .0036)
    say(b, 100, ("machine_built", 0, 0, 2, .7), ("site_founded", 1, 1, -1, .1), ("leader_rises", 0, 11, 0, .3))
    n = len(b.events)
    assert say(b, 110, ("machine_built", 1, 1, 2, .7), ("site_founded", 1, 1, -1, .1), ("leader_rises", 0, 12, 0, .2)) == []
    assert len(b.events) == n and [x[0] for x in b.notices[-3:]] == [n] * 3
    assert chronicle(b).kinds["machine_built"].n > 1.9                 # yet the ranking knows how common they are
    kept = say(b, 120, ("conquest", 0, 10, 11, .01), ("famine", 0, 0, -1, .01), ("knowhow_lost", 0, 2, 10, .1))
    assert len(kept) == 3
    b.pop = {}
    assert len(say(b, 130, ("machine_built", 1, 1, 2, .7))) == 1       # nothing is called small before a frame has been seen


def test_the_same_machine_again_is_no_news_to_those_who_had_it():
    b = full()
    b.designs[2] = design(2, 90, .0036)
    say(b, 90, ("invention", 0, 2, 10, .5))
    b.designs[3] = design(3, 200, .0037, maker=11, parent=[2])
    assert say(b, 200, ("invention", 0, 3, 11, .5)) == []
    b.designs[4] = design(4, 1300, .0037, maker=12)                     # not learned from anyone
    e, = say(b, 1300, ("invention", 0, 4, 12, .5))
    assert "again" in e["title"] and "not by copying" in e["text"]
    b.designs[5] = design(5, 2200, .0100, maker=12, parent=[2])
    e, = say(b, 2200, ("invention", 0, 5, 12, .5))
    assert "best" in e["title"] and "three times as much" in e["text"]


def test_a_lost_machine_found_again():
    b = full()
    b.designs[2] = design(2, 90, .0036)
    say(b, 90, ("invention", 0, 2, 10, .5))
    say(b, 500, ("knowhow_lost", 0, 2, 10, .5))
    b.designs[3] = design(3, 520 + 52 * 30, .0036, maker=12)
    e, = say(b, 520 + 52 * 30, ("invention", 0, 3, 12, .5))
    assert e["title"].endswith("finds machine 2 again") and "30 years ago" in e["text"]


def test_a_long_reign_is_counted_from_its_start():
    b = full()
    say(b, 52, ("leader_rises", 0, 10, 0, .4))
    say(b, 52 * 40, ("leader_rises", 0, 10, 0, .6))                    # the same leader, told again for growing
    b.ranks = {10: 200}
    e, = say(b, 52 * 41, ("leader_dies", 0, 10, 0, 1.))
    assert "first came to lead 40 years before" in e["text"]


def test_one_entry_for_the_first_people():
    b = full()
    e, = say(b, 0, *(("first_people", u, u, -1, .25) for u in range(4)))
    assert "510 people begin in four camps" in e["text"] and all(b.site(u) in e["text"] for u in range(4)) and len(b.notices) == 3


def test_a_machine_still_standing_was_not_lost():
    b = full()
    b.designs[2] = design(2, 90, .0036)
    say(b, 90, ("invention", 0, 2, 10, .5))
    b.copies = {2: 3.}
    say(b, 500, ("knowhow_lost", 0, 2, 10, .5))
    b.designs[3] = design(3, 520 + 52 * 30, .0036, maker=12)
    e, = say(b, 520 + 52 * 30, ("invention", 0, 3, 12, .5))
    assert "invents it again" in e["title"]
    e, = say(b, 520 + 52 * 40, ("knowhow_lost", 0, 2, 11, .5))         # someone had learned it from one of the three
    assert "lost once before, 40 years ago" in e["text"]


def rows(*sites):
    """Frame rows; each site is {column: value}."""
    out = np.zeros((len(sites), len(SITE_FIELDS)), np.float32)
    for n in ("root_uid", "head", "sells", "buys", "craft", "l0", "l1", "l2", "l3", "l4", "l5", *(f"{x}{k}" for x in "du" for k in range(K.MACHINE_SLOTS))):
        if n in COL:
            out[:, COL[n]] = -1
    out[:, COL["fed"]] = 1
    for r, s in zip(out, sites):
        for n, v in s.items():
            r[COL[n]] = v
    return out


def season(b, f, r):
    """One frame without events; the stories it brought up."""
    n = len(b.events)
    b.pop = {int(x[0]): int(x[2]) for x in r}
    b._count(r)
    b._stories(f, 13 * f, r, 0)
    return b.events[n:]


def test_a_place_that_lives_by_one_good():
    b = full()
    def frames(food):
        town = dict(uid=0, pop=50, led=10, sells=0, sole=.9, sold=.5, food_in=food, farmers=.1)
        return rows(town, dict(uid=1, pop=60, led=10))
    told = [e for f in range(20) for e in season(b, f, frames(.8))]
    e, = [e for e in told if e["story"] == "one_good"]
    assert e["site_uid"] == 0 and e["frame"] >= 11 and "lives by selling" in e["title"] and "500 kg" in e["text"]
    b = full()
    assert not [e for f in range(20) for e in season(b, f, frames(.1)) if e["story"] == "one_good"]


def test_who_ate_is_counted_over_the_years():
    """The number of people in 'For three years ...' is the usual one of those years, not that of the last day."""
    def told(size):
        b = full()
        town = lambda n: dict(uid=0, pop=n, led=10, sells=0, sole=.9, sold=.5, food_in=.8, farmers=.1)
        return [e for f, n in enumerate(size) for e in season(b, f, rows(town(n), dict(uid=1, pop=60, led=10))) if e["story"] == "one_good"]
    e, = told([30] * 11 + [55])
    assert "what the 30 or so people of" in e["text"]
    assert not told([25] * 11 + [55])                          # another place by now
    assert len(told([25] * 11 + [55] * 12)) == 1               # told once that has held


def test_a_machine_bursting_again_and_again_is_one_story():
    b = full()
    b.designs[2], b.designs[3] = design(2, 10, 1.), design(3, 10, 1.)
    say(b, 20, ("machine_built", 0, 2, 0, .5))
    weeks, told = [100 + 30 * i for i in range(10)], []
    for f in range(1, 110):
        n = len(b.events)
        for s in weeks:
            if 13 * (f - 1) < s <= 13 * f:
                say(b, s, ("machine_burst", 0, 2, 0, .4))
        if f == 12:
            say(b, 150, ("machine_burst", 1, 2, 1, .4), ("machine_burst", 0, 3, 0, .4))       # another place, another machine
        season(b, f, rows(dict(uid=0, pop=200, d0=2, n0=3), dict(uid=1, pop=150)))
        told += [e for e in b.events[n:] if e["kind"] == "machine_burst"]
    assert [e.get("story") for e in told] == [None, None, None, "bursts", "bursts", "bursts_over"]
    first, _, _, a, c, end = told
    assert "three times" in a["text"] and "eight times" in c["text"] and "three copies" in c["text"]
    assert "ten times" in end["text"] and "From year 2 to year 8" in end["text"] and end["step"] > weeks[-1] + 520 and first["id"] in end["causes"]
    assert sum(x[2] == EV["machine_burst"] for x in b.notices) == 9          # each is still on record, week by week
    later, = say(b, 2000, ("machine_burst", 0, 2, 0, .4))                    # years after, it is news again
    assert "story" not in later


def test_a_row_of_bursts_ends_with_the_place():
    b = full()
    b.designs[2] = design(2, 10, 1.)
    say(b, 20, ("machine_built", 0, 2, 0, .5))
    for i in range(4):
        say(b, 100 + i, ("machine_burst", 0, 2, 0, .4))
    told = [e for f in range(8, 20) for e in season(b, f, rows(*[dict(uid=0, pop=200)] * (f < 12), dict(uid=1, pop=150)))]
    assert [e["story"] for e in told if e["kind"] == "machine_burst"] == ["bursts", "bursts_over"]
    assert "has none left" in told[0]["text"] and "Nobody lives at" in told[-1]["text"] and not b.warned


def test_a_machine_too_cool_to_melt_is_best_at_something_else():
    from kindling.economy import needs
    assert links.OPEN_FIRE == needs.OPEN_FIRE
    d = design(2, 0, 50., effect=words.SMELT)
    d["effect"][0][2] = 1.
    d["temp"] = [700.] * 8
    assert words.best(d) == (2, 1.)
    d["temp"] = [20.] * 7 + [900.]
    assert words.best(d) == (2, 1.)                            # hot where nothing lies in it
    d["temp"][0] = 701.
    assert words.best(d) == (words.SMELT, 50.)
    # rows of an older recording may say it is kept for melting: nobody is told so
    b = full()
    b.designs[2] = design(2, 0, 1.)
    b.designs[2]["effect"][1][words.SMELT] = .3
    assert not [e for f in range(12) for e in season(b, f, rows(*(dict(uid=u, pop=50, led=5, d0=2, n0=9, u0=words.SMELT) for u in range(4)))) if e["story"] == "other_use"]


def test_a_place_empties_and_comes_back():
    b = full()
    size = [80] * 20 + [30] * 12 + [85] * 8 + [80] * 8
    told = [e for f, n in enumerate(size) for e in season(b, f, rows(dict(uid=0, pop=n), dict(uid=1, pop=70), dict(uid=2, pop=60)))]
    down, back = [e for e in told if e["story"] in ("downfall", "comeback")]
    assert (down["story"], back["story"]) == ("downfall", "comeback") and down["id"] in back["causes"]
    assert "80 people" in down["text"] and "30" in down["text"] and "85" in back["text"]


def test_a_machine_kept_for_its_side_work():
    b = full()
    b.designs[2] = design(2, 0, 1.)
    b.designs[2]["effect"][1][0] = .3                                  # grinds on the side
    town = lambda u, use: dict(uid=u, pop=50, led=5, d0=2, n0=3, u0=use)
    odd = [e for f in range(12) for e in season(b, f, rows(*(town(u, 0) for u in range(4)))) if e["story"] == "other_use"]
    assert len(odd) == 1 and "kept for grinding" in odd[0]["title"] and "in the last two years" in odd[0]["text"]      # it looks back that far
    b = full()
    b.designs[2] = design(2, 0, 1.)
    assert not [e for f in range(12) for e in season(b, f, rows(*(town(u, 7) for u in range(4)))) if e["story"] == "other_use"]


def test_a_machine_as_good_at_both_is_not_put_to_odd_use():
    b = full()
    b.designs[2] = design(2, 0, .01)                                   # the work of three people, spinning
    b.designs[2]["effect"][1][0] = .145                                # and of as many, grinding
    town = lambda u: dict(uid=u, pop=50, led=5, d0=2, n0=3, u0=0)
    assert not [e for f in range(12) for e in season(b, f, rows(*(town(u) for u in range(4)))) if e["story"] == "other_use"]


def test_a_people_is_gone_only_when_it_stays_gone():
    def ends(back):
        b, told = full(), []
        b.peoples[7] = {"name": "the Olds", "folk": 0., "founded_step": 0, "ended_step": None, "roots": [[0, 10]], "from": None}
        for f in range(200, 220):
            b.peoples[7]["ended_step"] = 13 * 205 if f >= 205 and not (back and f >= 207) else None
            told += [e for e in season(b, f, rows(dict(uid=0, pop=90, root_uid=10 if f < 205 else 11))) if e["story"] == "people_end"]
        return told
    e, = ends(False)
    assert "the Olds" in e["text"] and "After 51 years" in e["text"]
    assert ends(True) == []


def test_a_raid_that_ends_in_conquest_is_one_story():
    b = full()
    say(b, 90, ("raid", 0, 12, 13, .9))
    e, = say(b, 100, ("raid", 0, 10, 11, .9), ("conquest", 0, 10, 11, .4))
    assert e["kind"] == "conquest"


def test_a_leader_who_gives_in_was_not_beaten():
    b = full()
    b.cast[11]["site_uid"] = 1
    e, = say(b, 100, ("conquest", 1, 10, 11, .4))
    assert e["title"] == f"{b.person(11)} gave in to {b.person(10)} without a fight" and "beat" not in e["text"].lower()
    b.cast[13]["site_uid"] = 3
    e, = say(b, 110, ("conquest", 100, 10, 13, .4))                    # only a village of theirs: 13 lives elsewhere
    assert e["title"] == f"{b.site(2)} gave in to {b.person(10)} without a fight"
    e, = say(b, 120, ("raid", 200, 12, 13, .9), ("conquest", 200, 12, 13, .4))
    assert e["title"] == f"{b.person(12)} conquers {b.person(13)}" and "beaten" in e["text"] and "without a fight" not in e["text"]


def test_a_place_is_a_camp_until_it_has_stood_a_year():
    b = full()
    b.add_site(7, 40, 1000, .1)
    b.present.add(7)
    b.pop[7] = 40
    b.cast[10]["site_uid"] = 7
    say(b, 1000, ("site_founded", 40, 7, -1, .9))
    x = b.site(7)
    e, = say(b, 1020, ("famine", 40, 7, -1, .5))
    assert e["title"] == f"Hunger at the {x} camp"
    e, = say(b, 1060, ("famine", 40, 7, -1, .9))
    assert e["title"] == f"Hunger at {x}"
    b.add_site(8, 60, 1000, .1)
    e, = say(b, 1020, ("site_abandoned", 60, 8, -1, .9))
    assert e["title"] == f"The camp at {b.site(8)} is over"


def test_many_raids_on_one_place_are_one_story():
    b, told = full(), []
    b.peoples = {5: {"name": "the Strong", "folk": 0., "founded_step": 0, "ended_step": None, "roots": [[0, 10], [390, 12]], "from": None}}
    b.root2pid, b.cast[11]["site_uid"] = {10: 5, 12: 5}, 1
    for f in range(1, 130):
        n, raid = len(b.events), f % 3 == 0 and f < 60
        b.pop = {0: 200, 1: 50}
        if raid:                                                       # 19 raids; the raiders' leader dies halfway
            lord = 10 if f <= 30 else 12
            say(b, 13 * f - 5, ("raid", 1, lord, 11, .4), *[("conquest", 1, lord, 11, .2)] * (f % 9 == 0))
        season(b, f, rows(dict(uid=0, pop=200), dict(uid=1, pop=50)))
        told += [e for e in b.events[n:] if e["kind"] in ("raid", "conquest")]
    assert [e.get("story") for e in told] == [None, None, "feud", "feud", "feud_over"]       # first raid, first conquest, and how it went on
    assert "eight times" in told[3]["text"] and "19 times" in told[4]["text"] and "in peace" in told[4]["title"]
    assert len(b.notices) >= 17 and set(told[2]["causes"]) <= {e["id"] for e in b.events}


def test_stories_bear_old_recordings_without_the_new_columns():
    b = full()
    for f in range(100):
        season(b, f, rows(dict(uid=0, pop=50, root_uid=10, d0=2, n0=3), dict(uid=1, pop=70, root_uid=11))[:, :33])
    assert "stories" not in b.warned and all(0 <= e["score"] <= 1 for e in b.events)


# --- every entry must be true, agree with the later ones and make sense on its own -----------------------------------------

def test_a_people_whose_last_leader_lives_has_not_died_out():
    """`Book` gives a people its name back when the leader it lost breaks free: nothing told in between may say it is gone."""
    def end(dead):
        b = full()
        b.cast[11]["site_uid"] = 1
        b.pop = {0: 90, 1: 60}
        for f in range(200, 212):                              # 11 leads the second place, then follows 10 for more than a year
            r = rows(dict(uid=0, pop=90, root_uid=10), dict(uid=1, pop=60, root_uid=11 if f < 205 else 10))
            b._allegiance(r, 13 * f)
            if f == 200:
                p = b.root2pid[11]
                b.peoples[p]["founded_step"] = 0
            if f == 206 and dead:
                b.cast[11]["died_step"] = 13 * f
            told = [e for e in season(b, f, r) if e["story"] == "people_end"]
            if told:
                break
        b._allegiance(rows(dict(uid=0, pop=90, root_uid=10), dict(uid=1, pop=60, root_uid=11)), 13 * 213)
        return told[0], b.peoples[p], b
    e, p, b = end(dead=False)
    assert p["ended_step"] is None                             # they are back, under the same name
    assert "no more" not in e["title"] and "died out" not in e["text"] and "no leader of their own" in e["title"]
    assert f"{b.person(11)}, who led them last, is still alive" in e["text"] and "year 52" in e["text"]
    e, p, _ = end(dead=True)
    assert "are no more" in e["title"] and "died out in year 52" in e["text"]


def machine_books():
    """Four places that run a spinner on the side as a grinder, long enough for every story about machines."""
    b = full()
    b.designs[2] = design(2, 0, 1.)
    b.designs[2]["effect"][1][0] = .3
    return b, lambda n: rows(*(dict(uid=u, pop=50, led=5, d0=2 if n else -1, n0=n, u0=0 if n else -1) for u in range(4)))


def test_texts_about_a_machine_name_it():
    b, at = machine_books()
    told = [e for f in range(12) for e in season(b, f, at(20))]
    told += [e for f in range(12, 30) for e in season(b, f, at(0))]
    assert {"other_use", "spread", "extinct"} <= {e["story"] for e in told}
    for e in told:
        if e["story"] in ("other_use", "spread", "extinct"):
            assert b.design(2) in e["text"].lower(), e
            assert "It can" not in e["text"], e
    b = book()
    b.designs[2] = design(2, 10, 1.)
    for k, step, m in (("machine_built", 90, .5), ("machine_built", 90 + 52 * 40, .5), ("machine_burst", 2200, .4), ("machine_worn_out", 2300, .6)):
        e, = say(b, step, (k, 0, 2, 0, m))
        assert b.design(2) in e["text"], e


def test_a_machine_that_stands_nowhere_is_not_called_the_last():
    b, at = machine_books()
    told = [e for f in range(30) for e in season(b, f, at(20 if f < 12 else 0)) if e["story"] == "extinct"]
    e, = told                                                  # somebody may set it up again: that has happened on every planet
    assert "last of" not in e["title"].lower() and "any more" in e["title"]


def test_a_copy_is_the_50th_only_once():
    b, at = machine_books()
    b.designs[2]["effect"][1][0] = 0.
    seen = [e["title"] for f, (n, k) in enumerate([(13, 4)] * 3 + [(2, 4)] * 3 + [(11, 5)] * 3) for e in
            season(b, f, rows(*(dict(uid=u, pop=50, d0=2, n0=n) for u in range(k)))) if e["story"] == "spread"]
    assert sum("50th" in t for t in seen) == 1 and len(seen) == 2 and "five places" in seen[1], seen


def test_a_burst_machine_is_as_old_as_it_was_last_set_up():
    b = book()                                                 # without a teller every one has an entry of its own
    b.designs[2] = design(2, 10, 1.)
    say(b, 90, ("machine_built", 0, 2, 0, .5))
    a, = say(b, 90 + 52 * 14, ("machine_burst", 0, 2, 0, .4))
    say(b, 900, ("machine_worn_out", 0, 2, 0, .2))
    say(b, 950, ("machine_built", 0, 2, 0, .5))
    c, = say(b, 976, ("machine_burst", 0, 2, 0, .9))
    assert "first set the kind up 14 years before" in a["text"] and "set the kind up again 6 months before" in c["text"]
    for i in range(6):
        c, = say(b, 980 + i, ("machine_burst", 0, 2, 0, .91 + .01 * i))
        assert "worst" not in c["text"]                        # `mag` is what the machine weighs, not the harm it did


def test_the_nearest_place_stood_at_the_time():
    b = full()
    b.sites[0]["ended_step"] = 995                             # given up a week before
    b.present -= {0}
    for u, cell, step in ((7, 3, 1000), (8, 2, 1006)):
        b.add_site(u, cell, step, .1)
        b.present.add(u)
    c = chronicle(b)
    assert words.nearest(c, b, 3, 1000, 7)[1] == 1             # not 8, which is closer but was founded later in the season
    assert words.nearest(c, b, 2, 1006, 8)[1] == 7
    assert words.nearest(c, b, 0, 990)[1] == 0                 # still there in that week, though not at the end of the season


def test_those_who_left_for_a_place_founded_later_were_on_the_road():
    b = full()
    b.add_site(7, 40, 1008, .1)
    b.present = {0, 1, 2, 7}
    b.track({u: 3 for u in range(10, 16)})
    b.track({u: 7 for u in range(10, 16)})
    b.sites[3]["ended_step"] = 1000
    e, = say(b, 1000, ("site_abandoned", 200, 3, -1, .9))
    assert f"made camp at {b.site(7)} a few weeks later" in e["text"]


def test_a_place_of_one_has_one_person():
    b = book()
    b.cast[10]["site_uid"], b.pop = 0, {0: 1, 1: 1}
    e, = say(b, 100, ("raid", 1, 10, 11, .9))
    assert f"{b.site(1)} has one person" in e["text"] and "1 people" not in e["text"]
    e, = say(b, 110, ("epidemic", 1, 1, -1, .9))
    assert "home to one person" in e["text"]


def test_a_quake_is_measured_against_quakes_and_damage_against_damage():
    b = book()
    for i in range(4):
        say(b, 100 + i, ("quake", 0, -1, -1, .3 + .1 * i))
    say(b, 110, ("quake", 0, 0, -1, .95))
    e, = say(b, 120, ("quake", 0, -1, -1, .9))                 # weaker than the damage above is large
    assert "strongest of five" in e["text"], e
    b = full()
    b.pop = {0: 200}
    hit = say(b, 100, ("quake", 0, -1, -1, .6), ("quake", 0, 0, -1, .7))[-1]
    assert "right beneath it" in hit["text"] and "0 km" not in hit["text"]


def test_stuff_is_not_explained_by_itself():
    b = full()
    b.plain_stuff = lambda slot: {20: "hard metal", 21: "clean coal", 22: "hard metal"}.get(slot, "ore")
    b.mats = [{"slot": 22, "src": [21, 20, 4], "name": "remorelul"}]
    assert words.stuff(b, 22) == "remorelul (hard metal)"
    b.mats = [{"slot": 22, "src": [21, -1, 4], "name": "remorelul"}]
    assert "clean coal" in words.stuff(b, 22)


def test_stuff_worked_further_is_named():
    b = book()
    b.plain_stuff = lambda slot: "grain" if slot in (0, 22) else "burnable dust"
    b.mats = [{"slot": 22, "src": [0, 21, 4], "name": "skanholmine"}]
    e, = say(b, 100, ("new_material", 0, 22, 0, .5))
    assert "makes skanholmine by" in e["text"] and "makes it" not in e["text"]


def test_a_town_of_machines_claims_only_what_is_counted():
    b = full()
    b.designs[2] = design(2, 0, 1.)
    b.pop = dict.fromkeys(range(8), 100)
    r = rows(dict(uid=0, pop=20, power=9., d0=2, n0=12), *(dict(uid=u, pop=100) for u in (1, 2, 3)), *(dict(uid=u, pop=100) for u in (0, 1, 2)))
    r[4:, 0] = [4, 5, 6]
    for u in (4, 5, 6):
        b.add_site(u, 300 + u, 0, .1)
    e, = [e for f in range(10) for e in season(b, f, r) if e["story"] == "machine_town"]
    assert "machine it has most of is machine 2, with twelve copies" in e["text"] and "most of the work" not in e["text"]


def test_a_loss_of_followers_is_not_called_a_place_that_fell():
    b = book()
    for i in range(5):
        e, = say(b, 100 + 600 * i, ("collapse", 0, 0, -1, .3 + .1 * i))
        assert "No place" not in e["text"]


def test_sickness_and_drought_that_come_back_are_not_new():
    b = full()
    b.pop = {0: 200}
    a, = say(b, 500, ("epidemic", 0, 0, -1, .5))
    c, = say(b, 503, ("epidemic", 0, 0, -1, .6))
    d, = say(b, 503 + 52 * 25, ("epidemic", 0, 0, -1, .9))
    assert "takes hold" in a["text"] and "flares up again" in c["title"] and "a few weeks before" in c["text"] and "again" not in d["title"]
    a, = say(b, 2000, ("drought", 0, -1, -1, .5))
    c, = say(b, 2026, ("drought", 0, -1, -1, .6))
    assert "sets in" in a["text"] and "is not over" in c["title"] and "sets in" not in c["text"]


def test_two_places_begin_to_trade_once():
    b = full()
    b.teller = None                                            # so that small news has entries too
    a, = say(b, 100, ("trade_opened", 0, 0, 1, .5))
    c, = say(b, 900, ("trade_opened", 1, 1, 0, .5))
    assert "again" not in a["title"] and a["title"].endswith("open a trade route") and c["title"].endswith("again") and "first opened in year 2" in c["text"]
    assert "first trade" not in a["text"] and "begin" not in a["text"]             # a few kilos a week are never reported


def test_a_place_that_comes_back_is_not_called_larger_than_ever():
    """It had 100 people once, longer ago than the storyteller looks back."""
    b = full()
    size = [100] * 8 + [38] * 74 + [10] * 14 + [60] * 4
    told = [e for f, n in enumerate(size) for e in season(b, f, rows(dict(uid=0, pop=n), dict(uid=1, pop=50)))]
    back, = [e for e in told if e["story"] == "comeback"]
    assert "had 40 people in year" in back["text"] and "Now it has 60, more than in year" in back["text"]


def test_the_one_who_brought_the_most_followers_is_named():
    b = full()
    b.teller = None
    *_, e = say(b, 500, ("merge", 0, 10, 11, .4), ("merge", 0, 10, 12, .05), ("leader_rises", 0, 10, 0, .5))
    assert f"{b.person(11)} had brought in" in e["text"]


def test_a_leader_who_moved_house_has_not_lost_followers():
    """A collapse is counted by place, and in five of six cases on two planets the leader had only moved away with everybody."""
    b = full()
    b.teller = None
    e, = say(b, 500, ("collapse", 0, 0, -1, .4))
    assert "No great leader lives at" in e["title"] and "loses" not in e["title"]


def raids(b, lords, until, taken=lambda f: False):
    """A season-by-season tale of raids on the second place; `lords(f)` is who comes in a season, or None."""
    told = []
    for f in range(1, until):
        b.pop = {0: 200, 1: 50}
        n = len(b.events)
        for lord in lords(f):
            say(b, 13 * f - 5, ("raid", 1, lord, 11, .4), *[("conquest", 1, lord, 11, .2)] * taken(f))
        season(b, f, rows(dict(uid=0, pop=200), dict(uid=1, pop=50)))
        told += b.events[n:]
    return told


def two_peoples():
    b = full()
    b.peoples = {5: {"name": "the Strong", "folk": 0., "founded_step": 0, "ended_step": None, "roots": [[0, 10]], "from": None},
                 6: {"name": "the Bold", "folk": 0., "founded_step": 0, "ended_step": None, "roots": [[0, 12]], "from": None}}
    b.root2pid, b.cast[11]["site_uid"] = {10: 5, 12: 6}, 1
    return b


def test_a_row_of_raids_says_who_followed_whom():
    b = two_peoples()
    e = [e for e in raids(b, lambda f: [10] * (f in (2, 4, 6)), 8, lambda f: f == 4) if e.get("story") == "feud"][-1]
    assert f"Once {b.site(1)} was beaten and had to follow the Strong." in e["text"]
    b = two_peoples()
    e = [e for e in raids(b, lambda f: [10] * (f in (2, 4, 6)), 8, lambda f: True) if e.get("story") == "feud"][-1]
    assert f"{b.site(1)} had to follow the Strong three times" in e["text"]


def test_a_place_is_not_in_peace_while_others_raid_it():
    b = two_peoples()
    e, = [e for e in raids(b, lambda f: [10] * (f in (2, 4, 6)) + [12] * (f == 40), 60) if e.get("story") == "feud_over"]
    assert "in peace" not in e["title"] and "but others have" in e["text"]


def test_raiders_who_lost_their_leader_are_not_just_quiet():
    b = two_peoples()
    b.peoples[5]["ended_step"] = 300
    e, = [e for e in raids(b, lambda f: [10] * (f in (2, 4, 6)), 60) if e.get("story") == "feud_over"]
    assert "since year 6 they have had no leader of their own" in e["text"]


def test_the_restless_are_told_with_the_years_they_were_counted_in():
    b = full()
    b.ranks = {11: 30}
    for i in range(6):
        say(b, 100 + 20 * i, ("split" if i % 2 else "merge", 0, 10, 11, .1))
    e, = [e for e in season(b, 17, rows(dict(uid=0, pop=50), dict(uid=1, pop=60))) if e["story"] == "restless"]
    assert "six times in ten years" in e["title"] and "each time" not in e["text"] and "today" in e["text"]


def test_a_short_past_is_not_called_twenty_years():
    b = full()
    def one(f, ladder):
        return rows(*(dict(uid=u, pop=40, root_uid=10 + u, led=35, deep=9 if u == 3 and ladder else 4, direct=12) for u in range(4)))
    told = [e for f in range(1, 40) for e in season(b, f, one(f, True)) if e["story"] == "deep"]
    assert told and "20 years" not in told[0]["text"] and "has ever had" in told[0]["text"]


def test_the_largest_place_for_most_of_a_time():
    def over(gap):
        b = full()
        size = lambda f: (60 if gap <= f < gap + 3 else 100, 80 if f < 60 else 140)
        e, = [e for f in range(1, 70) for e in season(b, f, rows(*(dict(uid=u, pop=n) for u, n in enumerate((*size(f), 30))))) if e["story"] == "eclipse"]
        return e["text"]
    assert "ten years or more" in over(-9) and "most of the last twelve years" in over(40)


def test_a_recording_told_again_sees_each_season_as_it_was():
    """The tables of a finished recording know only the end: a people that was away for a while must be away while it is told."""
    from kindling.watcher import again
    class Frame:
        def __init__(self, r):
            self.sites = r
        def site(self, name):
            return self.sites[:, COL[name]]
        def person(self, name):
            return np.array([10, 11]) if name == "uid" else np.array([0, 1]) if name == "site_uid" else np.zeros(2)
    b, away = full(), []
    for f in range(1, 9):
        r = rows(dict(uid=0, pop=90, root_uid=10), dict(uid=1, pop=60, root_uid=10 if 3 <= f < 6 else 11))
        again._close(b, f, 13 * f, 0, Frame(r))
        if f == 1:
            p = b.root2pid[11]
        away.append(b.peoples[p]["ended_step"])
    assert away == [None, None, 39, 39, 39, None, None, None] and len(b.peoples) == 2


# --- causes -----------------------------------------------------------------------------------------------------------

def test_causes_check_place_time_and_subject():
    b = book()
    q, near, far = say(b, 50, ("quake", 0, -1, -1, .6), ("quake", 1, 1, -1, .4), ("quake", 200, 3, -1, .4))
    assert near["causes"] == [q["id"]]                               # though both got their numbers after being told
    assert links.causes(far, chronicle(b), b) == []                  # the other side of the planet
    late, = say(b, 51, ("quake", 1, 1, -1, .4))
    assert late["causes"] == []                                      # last week's quake does not shake this week
    d, = say(b, 100, ("leader_dies", 0, 10, 0, .8))
    mine, other = say(b, 100, ("split", 0, 10, 12, .2), ("split", 0, 13, 14, .2))
    assert mine["causes"] == [d["id"]] and other["causes"] == []
    dry, = say(b, 200, ("drought", 100, -1, -1, .5))
    a, z = say(b, 230, ("famine", 100, 2, -1, .3), ("famine", 0, 0, -1, .3))
    assert a["causes"] == [dry["id"]] and z["causes"] == []
    assert say(b, 200 + 60, ("famine", 100, 2, -1, .3))[0]["causes"] == []      # the dry spell is too long ago
    end, stay = say(b, 262, ("site_abandoned", 100, 2, -1, .4), ("site_abandoned", 1, 1, -1, .4))
    assert a["id"] in end["causes"] and a["id"] not in stay["causes"]


def test_machine_chain():
    b = book()
    eff = [[0.] * 8 for _ in range(8)]
    eff[0][4] = 3.
    b.designs[2] = {"id": 2, "name": "a furnace", "what": "furnace", "text": "", "step": 10, "site_uid": 0, "maker_uid": 10, "parent": [],
                    "effect": eff, "temp": [900.] * 8, "part": [1], "mat": [4]}
    b.mats = [{"slot": 17, "src": [4, -1, 0], "name": "x", "text": "A red metal"}]
    made, built, new, elsewhere = say(b, 20, ("invention", 0, 2, 10, .5), ("machine_built", 0, 2, 0, .7), ("new_material", 0, 17, 0, .5),
                                      ("new_material", 100, 17, 2, .5))
    assert built["causes"] == [made["id"]] and new["causes"] == [built["id"]] and elsewhere["causes"] == []
    say(b, 40, ("machine_worn_out", 0, 2, 0, .2))
    assert say(b, 60, ("new_material", 0, 17, 0, .5))[0]["causes"] == []        # the furnace is gone
    gone, = say(b, 70, ("leader_dies", 0, 10, 0, .5))
    assert set(say(b, 70, ("knowhow_lost", 0, 2, 10, .5))[0]["causes"]) == {gone["id"], made["id"]}


def test_events_the_book_leaves_out_are_never_named():
    b = book()
    b.cap = 1
    out = say(b, 50, ("quake", 0, -1, -1, .1), ("site_abandoned", 1, 1, -1, .9), ("quake", 1, 1, -1, .9))
    assert len(out) == 1 and all(0 <= c < e["id"] for e in b.events for c in e["causes"])


# --- asking why (the reruns themselves are tested in test_why.py) ------------------------------------------------------

def test_a_summary_has_no_moment_to_rerun(tmp_path):
    e = {"id": 0, "kind": "collapse", "story": "downfall", "key": "downfall:1#1", "causes": [], "step": 40}
    a = watcher.why(e, tmp_path)
    assert a["trials"] == 0 and "no single week" in a["text"] and watcher.candidates(e, tmp_path) == []
