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
