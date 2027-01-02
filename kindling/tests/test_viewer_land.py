"""The land of the viewer (viewer/js/land) as geometry: rivers, ground, places for towns, roads, woods. Plain Node, no browser."""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    if not shutil.which("node"):
        pytest.skip("node is not here")
    rec = tmp_path_factory.mktemp("land") / "small"
    subprocess.run([sys.executable, HERE.parent / "tools/fake_recording.py", "--out", rec, "--n-face", "24", "--frames", "20"], check=True, capture_output=True)
    more = [d for d in [HERE.parent / "runs/tot"] if (d / "manifest.json").exists()]
    p = subprocess.run(["node", HERE / "viewer_land.mjs", rec, *more], capture_output=True, text=True, timeout=3600)
    print(p.stdout, p.stderr)
    return json.loads(p.stdout)


@pytest.fixture(scope="module")
def lands(result):
    assert len(result["lands"]) >= 4
    return result["lands"]


def each(lands, part, name):
    return {o["name"]: o[part][name] for o in lands}


def test_rivers_run_downhill_between_banks(lands):
    assert not any(each(lands, "rivers", "uphill").values())
    for o in lands:
        assert o["rivers"]["looked"] > 100 and o["rivers"]["shallowBanks"] <= 3, o["name"]


def test_rivers_join_without_a_jump(lands):
    for o in lands:
        r = o["rivers"]
        assert r["jumpPlace"] < .01 and r["jumpLevel"] < .001 and r["joinAngle"] < 2, o["name"]          # metres, metres, degrees
        assert r["jumpWidth"] < .5, o["name"]                                                           # from one point of the course to the next


def test_rivers_do_not_cross(lands):
    assert any(o["rivers"].get("segments", 0) > 50000 for o in lands)
    assert not any(each(lands, "rivers", "crossings").values())


def test_rivers_reach_the_sea(lands):
    assert max(o["rivers"]["dryMouths"] / o["rivers"]["reaches"] for o in lands) < .004


def test_coarse_lines_are_points_of_the_fine_one(lands):
    assert not any(each(lands, "rivers", "notSubset").values())


def test_no_seam_on_the_cube(lands):
    assert max(each(lands, "ground", "seam").values()) < .02                                            # metres, for a step of 3 mm


def test_what_is_drawn_is_what_one_stands_on(lands):
    small = sorted(each(lands, "ground", "drawn99").values())
    assert small[len(small) // 2] < .3 and small[-1] < 1.5                                               # a cliff may do that


def test_recorded_coast_is_kept(lands):
    assert max(o["ground"]["wrongSide"] for o in lands) < .003


def test_towns_stand_dry_and_apart(lands):
    for o in lands:
        t = o["towns"]
        assert t["wetPlaces"] == 0 and t["together"] == 0 and t["nearWater"] > 8, o["name"]


def test_roads_know_water(lands):
    for o in lands:
        r = o["roads"]
        assert r["ways"] > 10 and r["none"] <= r["ways"] * .1, o["name"]
        assert r["wet"] == r["wetEnds"] == r["lowDecks"] == r["steps"] == 0, o["name"]
        assert r["skew"] < .2, o["name"]                                                                # cosine between deck and flow
        assert r["detour"] < 4, o["name"]


def test_same_answers_in_any_order(lands):
    assert not any(each(lands, "roads", "differs").values())
    assert any("answers" in o for o in lands) and not any(o.get("answers", 0) for o in lands)


def test_land_changes_only_where_it_changed(lands):
    later = [o for o in lands if "unseenChange" in o]
    assert later and all(o["unseenChange"] < .3 for o in later)


def test_woods_cover_what_was_recorded(result):
    assert max(map(abs, result["wood"])) < .04


def test_quick_enough(lands):
    assert max(o["ms"] for o in lands) < 9000 and max(o["roads"]["msEach"] for o in lands) < 3000


# ---- what people saw wrong in the picture, each as a number (tests/viewer_land_flaws.mjs) -------------------------------

@pytest.fixture(scope="module")
def flaws():
    if not shutil.which("node"):
        pytest.skip("node is not here")
    more = [d for d in [HERE.parent / "runs/tot"] if (d / "manifest.json").exists()]
    p = subprocess.run(["node", HERE / "viewer_land_flaws.mjs", *more], capture_output=True, text=True, timeout=1500)
    print(p.stdout, p.stderr)
    return json.loads(p.stdout)


def test_no_road_or_cart_in_a_river(flaws):
    for o in flaws["lands"]:
        r = o["roads"]
        assert r["ways"] > 20 and r["none"] == 0 and r["wet"] == r["cuts"] == 0, o["name"]              # also none across a brook without a ford
    assert flaws["brook"] == 0


def test_roads_lie_on_the_ground_and_climb_gently(flaws):
    for o in flaws["lands"]:
        r = o["roads"]
        assert r["off"] < .02 and r["steep"] < .8 and r["steepest"] < 1.1, o["name"]                   # per cent of their length


def test_roads_do_not_turn_back(flaws):
    for o in flaws["lands"]:
        r = o["roads"]
        assert r["corners"] == 0 and r["back"] == 0 and r["twice"] <= 1 and r["beside"] < .15, o["name"]


def test_no_tears_craters_or_cliffs_round_towns(flaws):
    for o in flaws["lands"]:
        g = o["ground"]
        assert g["looked"] > 40 and g["cuts"] == g["steps"] == 0 and g["cliffs"] <= 1 and g["rims"] <= 1, o["name"]


def test_rivers_lie_in_their_valleys(flaws):
    for o in flaws["lands"]:
        r = o["rivers"]
        assert r["dams"] <= 2 and r["falls"] < .25 and r["kinks"] == 0 and r["bends"] > .19, o["name"]


def test_no_water_above_its_bank_and_no_river_breaks_off(flaws):
    """Streams once ran metres above a lower river close by, or ended in a meadow before a wide one; a town's terrace lay below its brook. Most of it was on molorel."""
    lands = list(flaws["lands"])
    if (HERE.parent / "runs/molorel/manifest.json").exists():
        p = subprocess.run(["node", HERE / "viewer_land_flaws.mjs", HERE.parent / "runs/molorel"], capture_output=True, text=True, timeout=900, env={**os.environ, "ONLY": "banks"})
        lands += json.loads(p.stdout)["lands"]
    for o in lands:
        b = o["banks"]
        assert b["looked"] > 10000 and b["places"] > 1000, o["name"]
        assert b["above"] == b["dry"] == b["bay"] == b["low"] == 0, (o["name"], b)


def test_no_scoops_beside_streams(flaws, tmp_path):
    """Behind the hairpins of a stream the hillside had a crater with a sharp rim, and springs stood on walls. Most of it was on khumavel and slandezina2."""
    def ask(run, script):
        p = subprocess.run(["node", script, HERE.parent / "runs" / run], capture_output=True, text=True, timeout=900, env={**os.environ, "ONLY": "scoops"})
        assert p.returncode == 0, p.stderr[-2000:]
        return json.loads(p.stdout)["lands"]
    there = [r for r in ("khumavel", "molorel") if (HERE.parent / "runs" / r / "manifest.json").exists()]
    lands = list(flaws["lands"]) + [o for r in there for o in ask(r, HERE / "viewer_land_flaws.mjs")]
    for o in lands:
        s = o["scoops"]
        assert s["looked"] > 100000 and s["walls"] == s["creases"] == 0, (o["name"], s)
    if "khumavel" in there:          # and the question is asked well: with the old weights behind a bend it finds them
        for d in ("viewer", "tests"):
            shutil.copytree(HERE.parent / d, tmp_path / d, ignore=shutil.ignore_patterns("picture", "__pycache__"))
        f = tmp_path / "viewer/js/land/land.js"
        good = f.read_text()
        bad = good.replace("on > 0 ? on : 0) * R_M", "1) * R_M")
        assert bad != good
        f.write_text(bad)
        assert ask("khumavel", tmp_path / "tests/viewer_land_flaws.mjs")[0]["scoops"]["walls"] > 0          # (the last is a planet made up)


def test_rivers_are_drawn_on_the_ground_at_every_height(flaws):
    for o in flaws["lands"]:
        d = o["drawn"]
        assert d["points"] > 5000 and d["sunk"] == 0 and d["megabytes"] < 4, o["name"]


def test_single_trees_are_the_wood_seen_from_afar(flaws):
    for o in flaws["lands"]:
        assert o["woods"]["worst"] < .04 and o["woods"]["thin"] < .08, o["name"]


def test_an_edit_moves_nothing_far_away(flaws):
    e = flaws["edit"]
    assert e["places"] > 5000 and e["moved"] == 0 and e["changed"] < 5
    assert e["drowned"] == 1 and e["nobody"] == 1                                                       # a town under water, and none at all
    assert e["differs"] == 0 and e["sameKeys"] > 10 and e["staleKeys"] == 0                             # roads kept over an edit are those one would find anew


def test_the_source_never_leaves_one_waiting(flaws):
    s = flaws["source"]
    assert s["lateAnswer"]                                      # nothing is not an answer for a square of ground
    assert s["early"] == 6 and s["earlyBefore"] and s["sameEarly"]                                      # the planet before the first land, and it does not jump
    assert s["last"] == "edit14" and 2 < s["shown"] <= 15 and s["nulls"] == 0                           # edits faster than it builds
    assert s["forgot"] and s["raised"] < 30 and s["none"] and s["after"] and s["held"] <= 8.5                 # raised: its place among 60, where it was the 55th
