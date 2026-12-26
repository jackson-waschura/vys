"""The camera under thousands of made-up gestures: held ground stays held, and no place on the planet is special."""
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_camera_is_the_same_everywhere():
    r = subprocess.run(["node", ROOT / "tests/viewer_camera.mjs", "4000"], capture_output=True, text=True, timeout=120)
    print(r.stdout)
    assert r.returncode == 0, r.stdout + r.stderr
