"""The land is worked out with sines and logarithms of our own (viewer/js/exact.js), the same digits in every engine, or a book of roads does not fit on a phone."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_exact():
    o = json.loads(subprocess.run(["node", str(Path(__file__).parent / "viewer_exact.mjs")], capture_output=True, text=True, check=True).stdout)
    assert o["off"] < 1e-13
    assert o["left"] == []          # whatever shapes the land asks exact.js
    assert o["digits"] == DIGITS


DIGITS = {'sin': 1676798477, 'cos': 3395886622, 'tan': 3694326872, 'atan': 2678312131, 'atan2': 1045799707, 'asin': 4064556941, 'log': 630353400, 'log2': 1484056741, 'exp': 781474301, 'pow': 3683371718, 'square': 1067545886, 'two': 4051496701}
