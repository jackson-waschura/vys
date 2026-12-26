"""The JavaScript reader must give back exactly what the Python writer wrote."""
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_reader_matches_writer(tmp_path):
    subprocess.run([sys.executable, ROOT / "tools/fake_recording.py", "--out", tmp_path, "--frames", "250", "--n-face", "24"], check=True, timeout=60)
    r = subprocess.run(["node", ROOT / "tests/viewer_data.mjs", tmp_path], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_sharpness_follows_a_made_up_phone():
    r = subprocess.run(["node", ROOT / "tests/viewer_pace.mjs"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_town_in_small_steps_is_the_same_town():
    r = subprocess.run(["node", ROOT / "tests/viewer_town.mjs"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
