"""Towns laid out on made-up lands, and on a recording where one is at hand, and measured: tests/viewer_town.mjs.

For many towns of the long recordings: MOST=60 node tests/viewer_town.mjs runs/tot ...
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

# things that may not happen in a single town
NEVER = [
    "overlap", "inStreet", "inWay", "wet", "floating", "wheelDry",                                            # what stands
    "fieldWet", "fieldOnStreet", "fieldOnHouse", "fieldOnField", "fieldOnWork",                               # fields
    "streetWet", "streetUp", "sharp", "cutOff", "looseEnd", "falling", "apart",                               # streets, at every size of the town
    "yardTaken", "dockTaken", "farDoor", "routeWet", "longWay", "twins",                                      # machines, people, neighbours
]


@pytest.fixture(scope="module")
def measured():
    runs = [p for p in [ROOT / "runs/tot"] if (p / "sites.json").exists() and (p / "manifest.json").exists()]
    r = subprocess.run(["node", ROOT / "tests/viewer_town.mjs", *runs], capture_output=True, text=True, timeout=900,
                       env={**os.environ, "MOST": os.environ.get("MOST", "8")})
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


def test_nothing_stands_in_anything_else(measured):
    bad = {f"{o['name']}: {k}": (o[k], o["first"].get(k)) for o in measured["lands"] for k in NEVER if o[k]}
    assert not bad
    for o in measured["lands"]:
        assert o["routeWall"] <= .01 * o["routes"], o["first"].get("routeWall")


def test_a_plan_does_not_depend_on_how_it_is_asked(measured):
    for o in measured["lands"]:
        assert not o.get("differs"), "in steps, twice, not the same"
        assert not o.get("order"), "another town asked first, not the same"
    assert measured["source"] is True and measured["drowned"] is None


def test_shapes_stay_on_their_ground(measured):
    assert measured["outside"] == []


def test_every_place_has_room(measured):
    for o in measured["lands"]:
        assert o["towns"] >= 8 and o["homes"][0] >= 138, "room for 900 people everywhere"          # homes(900) = 138.2
        assert o["none"] == 0
    assert 9 < measured["sizes"]["v60"] < 13 and measured["sizes"]["v900"] < 140


def test_steps_are_small(measured):
    # the best of four goes at each step; quiet machines stay near 1 ms, a busy one is given room
    assert max(o["step"] for o in measured["lands"]) < 5


def test_a_town_reads_well_from_above():
    # paths run into their yards and straight home, streets end at houses, no yard is bare, mills stand at the river, what hides the view steps aside
    if not (ROOT / "runs/tot/manifest.json").exists() or not (ROOT / "runs/tot/sites.json").exists():
        pytest.skip("no recording at hand")
    r = subprocess.run(["node", ROOT / "tests/picture/town.mjs", ROOT / "runs/tot", "12"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]


def test_every_path_reaches_the_square():
    # with one house as with ninety: no path begins in the meadow because the road it goes on by is not there yet
    if not (ROOT / "runs/tot/manifest.json").exists() or not (ROOT / "runs/tot/sites.json").exists():
        pytest.skip("no recording at hand")
    r = subprocess.run(["node", ROOT / "tests/picture/paths.mjs", ROOT / "runs/tot", "12"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
