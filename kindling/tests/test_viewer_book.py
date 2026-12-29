"""The book of roads (viewer/js/land/book.js, tools/bake_roads.mjs): what is written down is what the viewer would have found, only sooner."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "runs/phone-test"
pytestmark = pytest.mark.skipif(not shutil.which("node") or not (REC / "manifest.json").is_file(), reason="needs node and runs/phone-test")


def test_a_book_says_what_seeking_would_find(tmp_path):
    book = tmp_path / "roads.bin"
    r = subprocess.run(["node", "tools/bake_roads.mjs", str(REC), "--out", str(book), "--minutes", "1"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["node", "tests/viewer_book.mjs", str(REC), str(book)], cwd=ROOT, capture_output=True, text=True, timeout=600, env={**os.environ, "FRAME": "5"})
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o["number"] >= 0, "the book does not know its own land"
    assert o["towns"] and o["differ"] == 0 and o["far"] < .05, o          # metres
    assert o["read"] < o["seek"] / 5, o
