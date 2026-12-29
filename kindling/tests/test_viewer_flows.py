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
    # and over all the years no road appears or vanishes at one blow, nor depends on what was looked at before
    p = subprocess.run(["node", HERE / "picture/flows.mjs", rec], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]


@pytest.mark.skipif(shutil.which("node") is None or not (HERE.parent / "runs/tot/manifest.json").exists(), reason="needs Node and the recording runs/tot")
def test_lines_of_roads():
    """No sharp corner in an open meadow, no two roads that creep along beside each other: tests/picture/roads-lines.mjs."""
    p = subprocess.run(["node", HERE / "picture/roads-lines.mjs"], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout + p.stderr[-2000:]


def test_no_code_behind_a_comment():
    """On long lines a comment easily swallows the statement after it: once it was the line that gives roads their colour."""
    import re
    lost = re.compile(r"//[^`']*(\bgl_(FragColor|Position)\b|;\s*(const|let|if|for|return|float|vec\d)\b)|//.*[a-z] \w+(\.\w+)+\([^)]*\);\s*$|//.*[a-z)] \w+(\.\w+)* [-+*/]?= [^=].*;\s*$")
    bad = [f"{f.name}:{n}: {m.group()[:90]}" for f in sorted((HERE.parent / "viewer/js").rglob("*.js")) for n, line in enumerate(f.read_text().splitlines(), 1)
           if not line.lstrip().startswith("//") and (m := lost.search(line))]
    assert not bad, "\n".join(bad)
