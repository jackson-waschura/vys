"""Counterfactual reruns: planted causes are found, bystanders and mere chance are not credited."""
import json
import math
import re
import jax, jax.numpy as jnp, numpy as np, pytest
from kindling import history, watcher
from kindling.core import config as K, events
from kindling.core.names import EV
from kindling.core.state import empty_world
from kindling.watcher import answer, ask, odds as J, rerun

CFG = K.Cfg(8, 64, 8, 8, 8, 4)


# --- judging ----------------------------------------------------------------------------------------------------------

def test_verdicts():
    v = lambda *a, **k: J.judge(*a, **k)["verdict"]
    assert v(12, 12, 0, 12) == "needed" and v(1, 12, 11, 12) == "held_back"
    assert v(12, 12, 11, 12) == "anyway" and v(1, 12, 0, 12) == "luck" and v(6, 12, 4, 12) == "unclear"
    assert v(5, 12, 5, 12, flips=0) == "untouched" and v(5, 12, 5, 12, flips=4) == "unclear" and v(12, 12, 0, 12, flips=12) == "needed"
    assert v(1, 1, 0, 1) == "unclear" and v(0, 0, 0, 0) == "unclear"
    assert v(8, 12, 2, 12) == "needed" and v(8, 12, 2, 12, tests=3) != "needed"
    assert v(6, 6, 0, 6, tests=9) == "needed"                 # a clean first look is enough
    assert math.isclose(J.fisher(3, 4, 1, 4), 34 / 70)


def test_rank_test_is_exact():
    assert math.isclose(J.ranks([1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]), 2 / 924)
    assert J.ranks([1, 1, 1], [1, 1, 1]) == 1. and J.ranks([], [1]) == 1.
    assert math.isclose(J.ranks([0, 0], [0, 5]), 1.)
    assert math.isclose(J.ranks([1, 2], [3, 1000]), J.ranks([3, 4], [1, 2])) and math.isclose(J.ranks([1, 2], [3, 1000]), 1 / 3)


def test_seldom_fooled_though_it_looks_three_times():
    """Both sides alike: how often is anything claimed, with every early look and both outcomes counted?"""
    rng, wrong, n = np.random.default_rng(0), 0, 700
    looks = (*ask.LOOKS, 20)
    for _ in range(n):
        hit, pop = rng.random((2, 20)) < rng.choice([.1, .5, .9]), rng.poisson(rng.choice([2, 40]), (2, 20)).tolist()
        for m in looks:
            p = {"again": J.fisher(int(hit[0].sum()), 20, int(hit[1].sum()), 20), "people": J.ranks(pop[0][:m], pop[1][:m])}
            if min(J.holm(p, {"people": len(looks)}).values()) < J.SURE:
                wrong += 1
                break
    assert wrong / n <= .05


def test_a_random_neighbour_seldom_passes_for_the_cause():
    """Losing any one person undoes the event for good or never does. Whoever is asked about, the claim must be rare."""
    rng = np.random.default_rng(1)
    for share in (.02, .05, .1, .2, .3, .5):
        undoes = rng.random((4000, 21)) < share
        assert np.mean([u[0] and J.bystander(int(u[1:].sum()), 20) < J.SURE for u in undoes]) < .055
    assert J.bystander(1, 20) < J.SURE < J.bystander(2, 20) and J.bystander(0, 7) < J.SURE < J.bystander(0, 6) and J.bystander(0, 0) == 1.


def test_strong_finding_makes_room_for_the_next():
    p = J.holm({"again": 1e-6, "people": .01}, {"people": 3})
    assert p["again"] < 1e-5 and math.isclose(p["people"], .03)
    assert math.isclose(J.holm({"again": .5, "people": .01}, {"people": 3})["people"], .06) and J.holm({"a": .9, "b": .8})["a"] == 1.


# --- telling ----------------------------------------------------------------------------------------------------------

def found(**kw):
    d = dict(change="Without Aatlac", kind="person", reruns=16, reruns_far=16, same=2, with_same=15, verdict="needed", p=.001, never="nobody settled there",
             place="Conope", years=20, people=10., with_people=50., around=100., with_around=150., p_people=.001, raw_p_people=.0001, each_again=[[], []],
             window=52, whence="from the same place", early=0, with_early=0, comes_back=True, fresh=0, fresh_trials=0)
    return {**d, **kw}


def test_plain_words():
    head, text, v = answer.tell(found(), "Aatlac")
    assert head == "Without Aatlac, Conope would have had about 40 fewer people 20 years later: 10 instead of 50." and v == "needed"
    assert "In 14 of 16 reruns without Aatlac nobody settled there within a year" in text and "in 1 of 16" in text
    assert "middle values of 6 reruns" in answer.tell(found(reruns_far=6), "Aatlac")[1]
    round_about = lambda **k: "Within 100 km about as many" in answer.tell(found(**k), "Aatlac")[1]
    assert round_about(with_around=105.) and not round_about() and not round_about(around=200., with_around=100.)
    assert "20 years later nobody lived at Conope in most of the 16 reruns" in answer.tell(found(people=0., with_people=0., p_people=1., never="people did not give up Conope"), "Aatlac")[1]
    luck = answer.tell(found(same=0, with_same=1, verdict="luck", p=1., p_people=1., raw_p_people=1.), "Aatlac")[1]
    assert luck.startswith("This was luck") and luck.count(".") == 1
    tell = lambda **k: answer.tell(found(**k), "Aatlac")
    assert tell(same=9, with_same=16, p_people=1.)[0] == "Without Aatlac, this would have been less likely."          # it still came more often than not
    assert "about as large" not in tell(p_people=1., raw_p_people=.4)[1] and "about as large" in tell(p_people=1., raw_p_people=.4, people=45.)[1]
    assert tell(verdict="sooner", early=15, p_people=1.)[1].startswith("Without Aatlac, this would have come sooner, not later. In 15 of 16 reruns")
    assert "It took luck as well: with nobody lost but other luck in the months before, it came in 1 of 8" in tell(fresh=1, fresh_trials=8)[1]
    assert tell(verdict="thread", p_people=1., same=0, with_same=14)[0].startswith("This hung on Aatlac, but not on Aatlac alone: it came in none of 16 reruns without Aatlac")
    assert "In 3 of those 14 it had come months earlier instead" in tell(early=3)[1]
    assert "of the same people" in tell(whence="of the same people")[1]
    assert tell(verdict="unclear", comes_back=False, p_people=1.)[1].startswith("The reruns cannot answer this")
    many = [answer.tell(found(verdict=v, p_people=p, people=a, kind=k, each_again=e, **m), who) for v in ("needed", "held_back", "anyway", "luck", "unclear", "sooner", "thread")
            for p in (.001, 1.) for a in (0., 10., 90.) for k, who in (("person", "Aatlac"), ("spared", "Aatlac"), ("hazard", ""), ("design", ""))
            for e in (None, [[], []]) for m in ({}, dict(machine=1, with_machine=15, does="spins thread", p_machine=.001))]
    for head, text, v in many:
        assert text.startswith(head) and v in ("needed", "held_back", "anyway", "luck", "unclear", "changed", "sooner", "thread")
        assert not re.search(r",,|  |\bNone\b|nan| ,|\.\.|_|statistic|p =", text), text


# --- reruns in a tiny made-up world -----------------------------------------------------------------------------------

class Toy:
    """Person 3 founds a breakaway in week 45 if alive, and place 0 then grows from 10 people to about 60 (planted cause).
    Hunger strikes site 1 then too, whoever lives, and its head is person 5 (planted non-cause). Rule over person 0's place
    falls in week 45 if person 0 is alive, but also in the weeks right after they are taken away: the shock of the removal
    itself, which must be told apart from the event. Anybody's death anywhere changes later luck. A raid in week 45 is pure luck."""
    __name__ = "toy"

    @staticmethod
    def step(w, cfg, g, key):
        key = jax.random.fold_in(key, w.ppl.alive.sum())
        u = jax.random.uniform(key, (4,))
        now = w.step == 44
        lives = lambda i: (w.ppl.alive & (w.ppl.uid == i)).any()
        ev = events.emit(w.ev, EV["split"], 0, 0, 3, .5, now & lives(3) & (u[0] < .95))
        ev = events.emit(ev, EV["famine"], 30, 1, -1, .4, now & (u[1] < .95))
        ev = events.emit(ev, EV["collapse"], 0, 0, 0, .5, jnp.where(lives(0), now & (u[2] < .95), w.step < 40))
        ev = events.emit(ev, EV["raid"], 30, 5, 6, .5, now & ((w.ppl.alive.sum() == 8) | (u[3] < .05)))
        grows = (w.step >= 44) & lives(3) & (w.sites.pop[0] < 60)
        pop = w.sites.pop.at[0].add(jnp.where(grows, (u[3] * 4).astype(jnp.int32), 0))
        return w.replace(ev=ev, sites=w.sites.replace(pop=pop))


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
                  sites=t.replace(alive=s < 2, uid=jnp.where(s < 2, s, -1), cell=jnp.where(s < 2, s * 30, -1), pop=(s < 2) * 10,
                                  head=jnp.where(s == 0, 0, jnp.where(s == 1, 5, -1))), next_uid=jnp.int32(8))
    d = tmp_path_factory.mktemp("w") / "run"
    with history.Recorder(w, CFG, d, step_fn=toy_step, publish_s=0, ckpt_every=1) as rec:
        rec.run(130)
    return d


@pytest.fixture(autouse=True)
def quiet_deaths(monkeypatch):
    """`people.kill` recounts every place, which this world has no people for."""
    from kindling import people
    monkeypatch.setattr(people, "kill", lambda w, died, cause="": w.replace(ppl=w.ppl.replace(alive=w.ppl.alive & ~died)))


def ask_toy(recorded, kind, **kw):
    e = next(e for e in history.Recording(recorded).events if e["kind"] == kind)
    return e, watcher.why(e, recorded, systems=SYSTEMS, step_fn=toy_step, **{"lead": 20, "years": 2, **kw})


def test_planted_cause_is_found_early(recorded):
    seen = []
    e, a = ask_toy(recorded, "split", progress=lambda x, t: seen.append(x))
    assert a["verdict"] == "needed" and a["without_uid"] == 3 and a["same"] == 0 and a["with_same"] >= 16
    assert a["reruns"] == a["trials"] == 20 and a["reruns_far"] == 6         # clear at the first look, so it stopped there
    assert a["people"] < 20 and a["with_people"] > 50 and "fewer people 2 years later" in a["headline"]
    assert seen == sorted(seen) and seen[-1] == 1.
    saved = history.Recording(recorded).why[e["id"]]
    assert saved == json.loads(json.dumps(a)) and {"text", "chain", "trials", "same", "without_uid"} <= set(saved) and e["id"] in saved["chain"]


def test_bystander_is_cleared(recorded):
    _, a = ask_toy(recorded, "famine")
    assert a["without_uid"] == 5 and a["verdict"] == "anyway" and a["text"].startswith("This would have happened without") and a["same"] >= 16


def test_shock_of_the_removal_is_not_counted(recorded):
    e, a = ask_toy(recorded, "collapse", save=False, only=[ask.Try("person", "Without the leader", 25, {"kill": 0}, uid=0, dice_from=45)])
    assert a["split_step"] == 25 and a["from_step"] >= 32 and a["with_same"] >= 16 and a["same"] == 0
    assert a["early"] == 20 and a["with_early"] == 0 and a["verdict"] == "sooner" and "sooner" in a["headline"] and a["trials"] == 0


def test_a_question_the_reruns_cannot_recognise(recorded, monkeypatch):
    """The event must come back when nothing is changed; if it does not, no person may be credited or cleared."""
    monkeypatch.setattr(ask, "sameness", lambda past, event: (lambda e: False, "nothing", "nothing happened"))
    _, a = ask_toy(recorded, "famine", save=False)
    assert a["comes_back"] is False and a["verdict"] == "unclear" and a["trials"] == 0 and "cannot answer" in a["text"]


def test_asking_again_uses_other_deaths(recorded):
    e = next(e for e in history.Recording(recorded).events if e["kind"] == "split")
    t, w = ask.Try("person", "Without", 25, {"kill": 3}, uid=3, dice_from=45), history.replay(recorded, 25, toy_step)
    lost = lambda dice: [(int(x.ch.kill), int(x.ch.kill_step)) for i in range(20)
                         for x in [ask._pair(e, t, (w, w), ask.peers(w, 3, 20, e["id"] + dice)[0], dice + i + 1, [])[1]]]
    assert lost(0) == lost(0) and set(lost(0)) != set(lost(1000))


def test_a_death_undone(recorded):
    """Had person 3 not died that week there would have been a split; that somebody else dies instead changes nothing."""
    _, a = ask_toy(recorded, "split", save=False, only=[ask.Try("spared", "Had they not died that week", 43, {}, uid=3)])
    assert a["same"] >= 16 and a["with_same"] == 0 and a["verdict"] == "held_back" and a["people"] > a["with_people"] + 20
    assert "more people 2 years later" in a["headline"]


def test_a_nudge_is_not_a_cause(recorded):
    """The raid came only because the week's luck fell one way; any death undoes it. Nobody may be credited."""
    _, a = ask_toy(recorded, "raid", save=False)
    assert a["without_uid"] == 5 and a["same"] <= 3 and a["verdict"] == "luck" and a["trials"] == 0 and a["reruns"] == 20
    assert a["text"].startswith("This was luck")


def test_time_budget_and_no_culprit(recorded):
    _, a = ask_toy(recorded, "famine", trials=40, budget_s=.01, years=9, save=False)
    assert a["reruns"] == 40 and a["reruns_far"] == ask.LOOKS[0] and 5 <= a["years"] < 9
    fire = {"id": 9, "kind": "fire", "step": 45, "cell": 60, "a": -1, "b": -1, "site_uid": -1, "causes": [], "mag": .5, "design": -1, "uid": -1}
    x = watcher.why(fire, recorded, save=False)
    assert x["trials"] == 0 and x["text"]


def test_side_by_side_equals_one_by_one(recorded):
    w = history.replay(recorded, 25, toy_step)
    make = lambda: [rerun.lane(w, rerun.change(kill=k, kill_step=30), s, 45) for k in (-1, 3) for s in (1, 2, 3)]
    a, b = make(), make()
    rerun.together(a, CFG, 90, systems=SYSTEMS)
    for x in b:
        rerun.carry_on(x, CFG, 90, systems=SYSTEMS)
    for x, y in zip(a, b, strict=True):
        assert all(bool((p == q).all()) for p, q in zip(jax.tree.leaves(x.w), jax.tree.leaves(y.w), strict=True))
    assert int(a[0].where[-1]["pop"][0]) > 50 and int(a[3].where[-1]["pop"][0]) == 10
    same = rerun.carry_on(rerun.lane(w, rerun.change(), 0), CFG, 65, systems=SYSTEMS)                   # no change, recorded dice
    r = history.Recording(recorded)
    assert same.where[-1]["pop"][0] == r.frame(5).site("pop")[0]


def test_peers_are_grown_and_from_the_same_place(recorded):
    w = history.replay(recorded, 13, toy_step)
    got, whence = ask.peers(w, 3, 16, 7)
    assert set(got) == {0, 1, 2, 4, 5, 6, 7} or set(got) <= {0, 1, 2}
    assert 3 not in got and got == ask.peers(w, 3, 16, 7)[0] and ask.peers(w, 99, 4, 7)[0] == [] and whence == "from anywhere"


def test_a_near_tie_counts_as_both():
    """A mill that also spins is a mill, whichever use comes out a hair ahead."""
    w = empty_world(CFG, jax.random.PRNGKey(0))
    unit = 1 / np.asarray(rerun._WORTH)
    eff = jnp.zeros_like(w.lib.prof.effect).at[0, 0, 0].set(1. * unit[0]).at[0, 1, 7].set(.99 * unit[7]).at[0, 2, 1].set(.2 * unit[1])
    s = w.sites.replace(alive=jnp.arange(8) < 2, machine=w.sites.machine.at[1, 3].set(0), count=w.sites.count.at[1, 3].set(2.))
    w = w.replace(lib=w.lib.replace(prof=w.lib.prof.replace(effect=eff)), sites=s)
    x = rerun.carry_on(rerun.lane(w, rerun.change(), 1), CFG, 3, systems=SYSTEMS)
    assert x.where[-1]["does"].tolist() == [0, 1 | 1 << 7, *[0] * 6]


def test_a_lukewarm_hearth_is_no_smelter():
    w = empty_world(CFG, jax.random.PRNGKey(0))
    eff = jnp.zeros_like(w.lib.prof.effect).at[:2, :, 4].set(9.).at[:2, :, 2].set(1.)
    s = w.sites.replace(alive=jnp.arange(8) < 2, machine=w.sites.machine.at[jnp.arange(2), 0].set(jnp.arange(2)), count=w.sites.count.at[:2, 0].set(1.))
    w = w.replace(lib=w.lib.replace(prof=w.lib.prof.replace(effect=eff, temp=w.lib.prof.temp.at[0].set(700.).at[1].set(1100.))), sites=s)
    x = rerun.carry_on(rerun.lane(w, rerun.change(), 1), CFG, 3, systems=SYSTEMS)
    assert x.where[-1]["does"].tolist()[:2] == [1 << 2, 1 << 4]


def test_changes_touch_one_thing(monkeypatch):
    monkeypatch.undo()
    w = empty_world(CFG, jax.random.PRNGKey(0))
    r = jnp.arange(CFG.max_people)
    w = w.replace(ppl=w.ppl.replace(alive=r < 4, uid=jnp.where(r < 4, r, -1), site=jnp.where(r < 4, 0, -1), know=w.ppl.know.at[:4, 0].set(0b110)),
                  lib=w.lib.replace(alive=jnp.arange(8) < 3), sites=w.sites.replace(alive=jnp.arange(8) < 1, machine=w.sites.machine.at[0, :2].set(jnp.array([1, 2])),
                                                                                  count=w.sites.count.at[0, :2].set(3.)))
    same = jax.tree.map(lambda a, b: bool((a == b).all()), rerun._begin(w, rerun.change()).replace(sites=w.sites), w)
    assert all(jax.tree.leaves(same))
    assert rerun._begin(w, rerun.change(kill=2)).ppl.alive[:4].tolist() == [True, True, False, True]
    assert rerun._begin(w, rerun.change(kill=2, kill_step=9)).ppl.alive[:4].all()                       # not yet
    x = rerun._begin(w, rerun.change(forget=1))
    assert int(x.ppl.know[0, 0]) == 0b100 and x.lib.alive[:3].tolist() == [True, False, True] and x.sites.machine[0, :2].tolist() == [-1, 2]
