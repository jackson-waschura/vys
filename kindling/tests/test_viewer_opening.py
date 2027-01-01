"""The opening (viewer/js/land/opening.js, tools/bake_opening.mjs): what is written down is to the last bit what the land's own worker makes, and it is refused where it does not belong."""
import gzip
import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECS = [r for r in (ROOT / "runs/tot", ROOT / "runs/fake") if (r / "manifest.json").is_file()]
pytestmark = pytest.mark.skipif(not shutil.which("node") or not RECS, reason="needs node and a recording")


def bake(*a):
    return subprocess.run(["node", "tools/bake_opening.mjs", *map(str, a)], cwd=ROOT, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("rec", RECS, ids=lambda r: r.name)
def test_opening(rec, tmp_path):
    f = tmp_path / "opening.bin"
    r = bake(rec, "--out", f)
    assert r.returncode == 0, r.stderr[-1500:]
    assert f.stat().st_size < 1.5e6
    r = bake(rec, "--check", f)
    assert r.returncode == 0 and "numbers are the same" in r.stdout, r.stdout + r.stderr[-1500:]
    raw = bytearray(gzip.decompress(f.read_bytes()))
    n = struct.unpack("<I", raw[:4])[0]
    head = json.loads(raw[4:4 + n])
    # one bit wrong in the lists is found
    bad = bytearray(raw)
    bad[-7] ^= 1
    f.write_bytes(bytes(bad))
    assert bake(rec, "--check", f).returncode == 1
    # for another land, or by another program: refused
    for k, v, why in (("land", "elsewhere", "another land"), ("book", -1, "another kind"), ("form", -1, "another kind")):
        text = json.dumps({**head, k: v}).encode()
        f.write_bytes(struct.pack("<I", len(text)) + text + raw[4 + n:])
        r = bake(rec, "--check", f)
        assert r.returncode == 1 and why in r.stderr, k


@pytest.mark.parametrize("rec", RECS, ids=lambda r: r.name)
def test_the_land_takes_over_unseen(rec, tmp_path):
    f = tmp_path / "opening.bin"
    assert bake(rec, "--out", f).returncode == 0
    r = subprocess.run(["node", "tests/viewer_opening.mjs", str(rec), str(f)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    o = json.loads(r.stdout)
    good, wrong = o["good"], o["wrong"]
    assert o["off"] == 0, "the squares end up the same with an opening, without, and after a wrong one"
    assert good["opened"] and good["early"] and good["moved"] == 0 and good["towns"] == 0 and good["taken"] == 0 and not good["heard"], "nothing changes when the land comes"
    assert wrong["taken"] == 96 and any("does not fit" in h for h in wrong["heard"]), "a wrong one is noticed, and its squares are made anew"
