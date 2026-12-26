"""The land of the viewer (viewer/js/land) as geometry: rivers, ground, places for towns, roads, woods. Plain Node, no browser."""
import json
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
    p = subprocess.run(["node", HERE / "viewer_land.mjs", rec, *more], capture_output=True, text=True, timeout=200)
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
    assert max(o["ms"] for o in lands) < 9000 and max(o["roads"]["msEach"] for o in lands) < 400
