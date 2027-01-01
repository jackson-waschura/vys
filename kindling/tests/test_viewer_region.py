"""Houses, trees and bridges of the viewer (viewer/js/layers/region.js, props.js) as geometry. Plain Node, no browser."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent


def test_true_sizes_and_dry_bridges(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not here")
    rec = tmp_path / "small"
    subprocess.run([sys.executable, HERE.parent / "tools/fake_recording.py", "--out", rec, "--n-face", "24", "--frames", "20"], check=True, capture_output=True)
    for r in [d for d in [rec, HERE.parent / "runs/tot"] if (d / "manifest.json").exists()]:
        p = subprocess.run(["node", HERE / "viewer_region.mjs", r], capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-2000:]
        got = json.loads(p.stdout.splitlines()[-1])
        assert got["shapes"]["hut"][0] > 3
        assert got["bridges"] > 10 or r == rec


def test_towns_roads_trees_and_ground_go_together(tmp_path):
    """Limit zero: no house in a road, no tree in works, no works off the ground, also when the land changes while a town is being laid out."""
    if not shutil.which("node"):
        pytest.skip("node is not here")
    rec = tmp_path / "small"
    subprocess.run([sys.executable, HERE.parent / "tools/fake_recording.py", "--out", rec, "--n-face", "24", "--frames", "20"], check=True, capture_output=True)
    for r in [d for d in [rec, HERE.parent / "runs/denokene"] if (d / "manifest.json").exists()]:
        p = subprocess.run(["node", HERE / "viewer_town_law.mjs", r, "8"], capture_output=True, text=True, timeout=900)
        assert p.returncode == 0, p.stderr[-2000:]
        got = json.loads(p.stdout.splitlines()[-1])
        assert got["towns"] > 2 and got["houses"] > 100 and got["works"] > 10 and got["trees"] > 1000
        assert got["moved"] > 1 or r == rec


@pytest.mark.parametrize("name, town", [("citlixco", "7,1,14"), ("molorel", "67,35,90")])
def test_a_town_knows_the_roads_that_only_come_by(name, town):
    """Two towns whose plans did not know of a road between two others, which then ran through their houses."""
    if not shutil.which("node"):
        pytest.skip("node is not here")
    rec = HERE.parent / "runs" / name
    if not (rec / "manifest.json").exists():
        pytest.skip("this recording is not here")
    p = subprocess.run(["node", HERE / "viewer_town_law.mjs", rec, town], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(p.stdout.splitlines()[-1])["houses"] > 100
