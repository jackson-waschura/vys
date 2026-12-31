"""The picture exam (tools/picture_exam.js). Always: every check passes a good picture and fails a bad one, and the places are chosen
sensibly. The exam itself takes a quarter of an hour of software rendering, so it runs when asked: KINDLING_EXAM=fast pytest tests/test_picture.py"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not here")


def test_every_check_can_pass_and_can_fail():
    p = subprocess.run(["node", HERE / "picture/selftest.js"], capture_output=True, text=True, timeout=100)
    assert p.stdout, p.stderr
    checks = json.loads(p.stdout)["checks"]
    assert len(checks) >= 34
    assert [c for c in checks if not (c[1] and c[2])] == [], p.stderr


def test_every_sabotage_still_fits_the_viewer():
    """The faults that the exam is tested with (tests/picture/sabotage.js) are edits of the viewer; whoever changes such a line mends the edit."""
    p = subprocess.run(["node", HERE / "picture/sabotage.js", "--check"], capture_output=True, text=True, timeout=100)
    assert p.returncode == 0, p.stdout + p.stderr


def test_places_cover_the_planet(tmp_path):
    subprocess.run([sys.executable, ROOT / "tools/fake_recording.py", "--out", tmp_path, "--n-face", "24", "--frames", "20"], check=True, capture_output=True)
    code = f"require({json.dumps(str(HERE / 'picture/places.js'))}).choose({json.dumps(str(tmp_path))}, {json.dumps(str(ROOT))}).then(l => console.log(JSON.stringify(l)))"
    p = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    names = {x["name"] for x in json.loads(p.stdout)}
    assert {"river town", "mouth", "coast", "mountain", "north pole", "south pole", "cube corner", "cube edge"} <= names


@pytest.mark.skipif(not os.environ.get("KINDLING_EXAM"), reason="set KINDLING_EXAM=fast (or full) to look at the pictures themselves")
def test_the_picture_is_right(tmp_path):
    out = os.environ.get("KINDLING_EXAM_OUT") or tmp_path
    p = subprocess.run([ROOT / "tools/look.sh", "node", ROOT / "tools/picture_exam.js", "--set", os.environ["KINDLING_EXAM"], "--out", out, "--minutes", "600"], capture_output=True, text=True)
    table = subprocess.run(["node", ROOT / "tools/picture_exam.js", "--table", "--set", os.environ["KINDLING_EXAM"], "--out", out], capture_output=True, text=True)
    assert p.returncode == 0 and table.returncode == 0, f"{table.stdout}\n{p.stderr}"
