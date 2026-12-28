"""Machines, docks, and people walking (viewer/js/machine, layers/machines.js, layers/people.js) as geometry. Plain Node, no browser."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    if not shutil.which("node"):
        pytest.skip("node is not here")
    real = HERE.parent / "runs/tot"
    if (real / "manifest.json").exists():
        return real
    rec = tmp_path_factory.mktemp("near") / "small"
    subprocess.run([sys.executable, HERE.parent / "tools/fake_recording.py", "--out", rec, "--n-face", "24", "--frames", "20"], check=True, capture_output=True)
    return rec


def ask(script, *args):
    p = subprocess.run(["node", HERE / script, *map(str, args)], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@pytest.fixture(scope="module")
def still(recording):
    return ask("viewer_near.mjs", recording)


@pytest.fixture(scope="module")
def life(recording):
    return ask("viewer_near_life.mjs", recording, 2, 24)


def test_hands_reach_their_grips(still):
    m = still["machines"]
    assert m["looked"] and m["reach"]["n"] <= m["grips"] * .01 and not m["still"]


def test_water_wheels_stand_in_the_river(still):
    assert not still["machines"]["wheelsDry"] and not still["machines"]["wetSort"]
    d = still["docks"]
    assert not d["none"] and not d["broken"] and not d["wallsLow"] and not d["crewInRiver"]
    assert d["offLevel"] < .05 and d["apart"] > 18                            # metres


def test_ways_keep_out_of_water_and_walls(still):
    w = still["ways"]
    assert w["asked"] and not w["none"] and not w["wet"] and not w["walls"] and not w["jump"]


def test_bridges_carry_whoever_crosses(still):
    b = still["bridges"]
    assert not b["none"] and not b["wet"] and b["deck"] == b["walked"]        # over the deck, above the water
    assert not b["air"], "somebody crosses where no bridge is built"


def test_a_day_in_a_town(life):
    assert life["towns"] and life["people"] and life["machines"] == life["asked"]
    assert life["aside"] < .02, "what is drawn stands beside its place"      # metres
    assert not life["wet"] and not life["apart"], life["bad"]
    assert life["sunk"] <= life["people"] * 1e-3 and life["inWall"] <= life["people"] * 1e-4, life["bad"]
    assert life["jumps"]["most"] < 5, life["bad"]                             # metres a second


def test_the_crowd_does_not_know_the_camera():
    """The same people at the same places, whichever way one comes to a town."""
    if not (HERE.parent / "runs/tot/manifest.json").exists():
        pytest.skip("needs the recording runs/tot")
    p = subprocess.run(["node", HERE / "picture/crowd.mjs", "tot:370", "--towns", "2,0"], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout + p.stderr
