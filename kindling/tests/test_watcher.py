import json
import math
import random
import jax, jax.numpy as jnp, numpy as np, pytest
from kindling import history, watcher
from kindling.core import config as K, events
from kindling.core.names import EV, EVENTS
from kindling.core.state import empty_world
from kindling.history.book import Book
from kindling.history.observe import SITE_FIELDS
from kindling.watcher import ask, links, odds as J, rerun, words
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
    assert "510 people begin at four places" in e["text"] and all(b.site(u) in e["text"] for u in range(4)) and len(b.notices) == 3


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
    assert len(odd) == 1 and "kept for grinding" in odd[0]["title"]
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


def test_stories_bear_old_recordings_without_the_new_columns():
    b = full()
    for f in range(100):
        season(b, f, rows(dict(uid=0, pop=50, root_uid=10, d0=2, n0=3), dict(uid=1, pop=70, root_uid=11))[:, :33])
    assert "stories" not in b.warned and all(0 <= e["score"] <= 1 for e in b.events)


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


# --- judging ----------------------------------------------------------------------------------------------------------

def test_verdicts():
    v = lambda *a, **k: J.judge(*a, **k)["verdict"]
    assert v(12, 12, 0, 12) == "needed" and v(1, 12, 11, 12) == "held_back"
    assert v(12, 12, 11, 12) == "anyway" and v(1, 12, 0, 12) == "luck" and v(6, 12, 4, 12) == "unclear"
    assert v(5, 12, 5, 12, flips=0) == "untouched" and v(5, 12, 5, 12, flips=4) == "unclear" and v(12, 12, 0, 12, flips=12) == "needed"
    assert v(1, 1, 0, 1) == "unclear" and v(0, 0, 0, 0) == "unclear"
    assert v(8, 12, 2, 12) == "needed" and v(8, 12, 2, 12, tests=3) != "needed"
    assert math.isclose(J.fisher(3, 4, 1, 4), 34 / 70)


def test_seldom_fooled():
    """Both arms alike: how often is a difference claimed?"""
    rng = np.random.default_rng(0)
    for rate in (.1, .5, .9):
        x = rng.binomial(12, rate, (4000, 2))
        table = {(a, b): J.judge(a, 12, b, 12)["verdict"] in ("needed", "held_back") for a in range(13) for b in range(13)}
        assert np.mean([table[a, b] for a, b in x.tolist()]) <= .05


# --- reruns in a tiny made-up world -------------------------------------------------------------------------------------

class Toy:
    """Person 3 founds a breakaway in week 45 if alive (planted cause). Hunger strikes site 1 then too, whoever lives, and
    its head is person 5 (planted non-cause). Rule over person 0's place falls in week 45 if person 0 is alive, but also in the
    weeks right after they are taken away: the shock of the removal itself, which must not pass for the event."""
    __name__ = "toy"

    @staticmethod
    def step(w, cfg, g, key):
        u = jax.random.uniform(key, (3,))
        now = w.step == 44
        live = (w.ppl.alive & (w.ppl.uid == 3)).any()
        ev = events.emit(w.ev, EV["split"], 0, 0, 3, .5, now & live & (u[0] < .95))
        ev = events.emit(ev, EV["famine"], 30, 1, -1, .4, now & (u[1] < .95))
        lead = (w.ppl.alive & (w.ppl.uid == 0)).any()
        ev = events.emit(ev, EV["collapse"], 0, 0, 0, .5, jnp.where(lead, now & (u[2] < .95), w.step < 32))
        return w.replace(ev=ev)


SYSTEMS = (Toy(),)


def toy_step(w):
    key = jax.random.fold_in(w.key, w.step)
    w = w.replace(ev=events.clear(w.ev))
    return Toy.step(w, CFG, None, jax.random.fold_in(key, 0)).replace(step=w.step + 1)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    w = empty_world(CFG, jax.random.PRNGKey(4))
    Q, S = CFG.max_people, CFG.max_sites
    r, s = jnp.arange(Q), jnp.arange(S)
    p, t = w.ppl, w.sites
    on = r < 8
    w = w.replace(ppl=p.replace(alive=on, uid=jnp.where(on, r, -1), born=jnp.full(Q, -1000), site=jnp.where(on, jnp.minimum(r // 4, 1), -1), health=on * 1.),
                  sites=t.replace(alive=s < 2, uid=jnp.where(s < 2, s, -1), cell=jnp.where(s < 2, s * 30, -1), pop=(s < 2) * 4,
                                  head=jnp.where(s == 0, 0, jnp.where(s == 1, 5, -1))), next_uid=jnp.int32(8))
    d = tmp_path_factory.mktemp("w") / "run"
    with history.Recorder(w, CFG, d, step_fn=toy_step, publish_s=0, ckpt_every=1) as rec:
        rec.run(65)
    return d


def test_a_summary_has_no_moment_to_rerun(recorded):
    e = {"id": 0, "kind": "collapse", "story": "downfall", "key": "downfall:1#1", "causes": [], "step": 40}
    a = watcher.why(e, recorded)
    assert a["trials"] == 0 and "no single week" in a["text"] and watcher.candidates(e, recorded) == []


def ask_toy(recorded, kind, **kw):
    e = next(e for e in history.Recording(recorded).events if e["kind"] == kind)
    return e, watcher.why(e, recorded, systems=SYSTEMS, step_fn=toy_step, lead=20, **{"trials": 12, **kw})


def test_planted_cause_is_found(recorded):
    seen = []
    e, a = ask_toy(recorded, "split", progress=lambda x, t: seen.append(x), max_tries=1)
    assert a["verdict"] == "needed" and a["without_uid"] == 3 and a["same"] == 0 and a["with_same"] >= 9 and a["trials"] == 12
    assert seen == sorted(seen) and seen[-1] == 1.
    saved = history.Recording(recorded).why[e["id"]]
    assert saved == json.loads(json.dumps(a)) and {"text", "chain", "trials", "same", "without_uid"} <= set(saved)
    assert e["id"] in saved["chain"] and f"in {a['same']} of 12" in saved["text"]


def test_planted_non_cause_is_cleared(recorded):
    _, a = ask_toy(recorded, "famine")
    assert a["without_uid"] == 5 and a["verdict"] == "anyway" and "probably have happened anyway" in a["text"]


def test_shock_of_the_removal_is_not_counted(recorded):
    from kindling.watcher.ask import Try
    e, a = ask_toy(recorded, "collapse", save=False, only=[Try("person", "without the leader,", 25, {}, {"kill": 0}, uid=0)])
    assert a["split_step"] == 25 and a["from_step"] >= 32 and a["with_same"] >= 9 and a["same"] == 0


def test_time_budget_and_no_culprit(recorded):
    _, a = ask_toy(recorded, "famine", trials=5000, budget_s=1.)
    assert 1 < a["trials"] < 5000 and a["trials"] == a["with_trials"]
    fire = {"id": 9, "kind": "fire", "step": 45, "cell": 60, "a": -1, "b": -1, "site_uid": -1, "causes": [], "mag": .5, "design": -1, "uid": -1}
    x = watcher.why(fire, recorded, save=False)
    assert x["trials"] == 0 and x["text"]


def test_changes_touch_one_thing():
    w = empty_world(CFG, jax.random.PRNGKey(0))
    r = jnp.arange(CFG.max_people)
    w = w.replace(ppl=w.ppl.replace(alive=r < 4, uid=jnp.where(r < 4, r, -1), site=jnp.where(r < 4, 0, -1), know=w.ppl.know.at[:4, 0].set(0b110)),
                  lib=w.lib.replace(alive=jnp.arange(8) < 3), sites=w.sites.replace(alive=jnp.arange(8) < 1, machine=w.sites.machine.at[0, :2].set(jnp.array([1, 2])),
                                                                                  count=w.sites.count.at[0, :2].set(3.)))
    same = jax.tree.map(lambda a, b: bool((a == b).all()), rerun._begin(w, rerun.change()).replace(sites=w.sites), w)
    assert all(jax.tree.leaves(same))
    x = rerun._begin(w, rerun.change(kill=2))
    assert x.ppl.alive[:4].tolist() == [True, True, False, True]
    x = rerun._begin(w, rerun.change(forget=1))
    assert int(x.ppl.know[0, 0]) == 0b100 and x.lib.alive[:3].tolist() == [True, False, True] and x.sites.machine[0, :2].tolist() == [-1, 2]
