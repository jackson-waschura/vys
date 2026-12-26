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
    p = subprocess.run(["node", HERE / "viewer_globe.mjs", rec], capture_output=True, text=True, timeout=100)
    print(p.stdout, p.stderr)
    return json.loads(p.stdout)


def test_draws_without_complaint(result):
    assert result["errors"] == []
    assert result["glError"] == 0


def test_towns_stay_on_land(result):
    assert result["wrongSide"] <= 0


def test_no_seam_between_faces(result):
    assert result["seamMetres"] < 12


def test_patches_stay_few(result):
    assert max(result["patches"].values()) < 400


def test_dispose_frees_everything(result):
    before, after = result["textures"]
    assert before > after and after <= 4      # what the shell itself holds: three frames and the land
    assert result["meshes"] == 0
