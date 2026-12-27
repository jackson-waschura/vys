"""The globe layer in a real (software) WebGL context. Needs node with playwright; skipped without them."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    if not shutil.which("node") or subprocess.run(["node", "-e", "require('playwright')"], cwd=HERE).returncode:
        pytest.skip("node with playwright is not here")
    rec = tmp_path_factory.mktemp("rec")
    subprocess.run([sys.executable, HERE.parent / "tools/fake_recording.py", "--out", rec, "--n-face", "24", "--frames", "20"], check=True, capture_output=True)
    p = subprocess.run(["node", HERE / "viewer_globe.mjs", rec], capture_output=True, text=True, timeout=170)
    print(p.stdout, p.stderr)
    return json.loads(p.stdout)


def test_draws_without_complaint(result):
    assert result["errors"] == []
    assert result["glError"] == 0


def test_every_cell_on_its_side_of_the_shore(result):
    assert result["wrongSide"] == 0


def test_the_drawn_shore_is_the_lands(result):
    assert result["shores"] > 100
    assert result["shoreOff"] < .1, result["shoreOff"]      # mean, in steps between points; cutting it by height gave .2, seen as saw teeth
    assert result["shoreSeam"] == 0


def test_ground_comes_and_has_no_holes(result):
    assert all(result["calm"].values()), result["calm"]
    assert not any(result["holes"].values()), result["holes"]


def test_the_ground_told_is_the_ground_drawn(result):
    assert result["off"] < 1, result["told"]                # [height of the eye in km, metres told, metres in the land]


def test_squares_stay_few(result):
    assert 0 < min(result["patches"].values()) and max(result["patches"].values()) < 400


def test_dispose_frees_everything(result):
    before, after = result["textures"]
    assert before > after and after <= 6      # what the shell itself holds: three frames, the land, the ground cloth
    assert result["meshes"] == 0
