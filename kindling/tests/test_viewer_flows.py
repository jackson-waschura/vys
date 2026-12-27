"""Roads and what goes on them (viewer/js/ways.js), measured without a browser: the same moment has the same roads, they run from seat
to seat, carts keep out of the water, boats stay in it."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent


def test_roads_and_loads(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not here")
    rec = tmp_path / "small"
    subprocess.run([sys.executable, HERE.parent / "tools/fake_recording.py", "--out", rec, "--n-face", "24", "--frames", "90"], check=True, capture_output=True)
    p = subprocess.run(["node", HERE / "viewer_flows.mjs", rec], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    got = json.loads(p.stdout.splitlines()[-1])
    assert got["roads"] > 0 and got["carts"] > 100
    assert got["boats aground"] <= got["boats"] * .002
