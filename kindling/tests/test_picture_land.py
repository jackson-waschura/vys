"""What the eyes that looked at the picture found wrong with the land and the camera, and must not come back. Plain Node, no browser: see tests/picture/land.mjs."""
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/tot"


@pytest.mark.skipif(shutil.which("node") is None or not (RUN / "manifest.json").exists(), reason="needs Node and the recording runs/tot")
@pytest.mark.parametrize("part", ["camera", "squares", "valleys", "wiggle", "mountains", "roads"])
def test_land(part):
    p = subprocess.run(["node", ROOT / "tests/picture/land.mjs", "--only", part, RUN], capture_output=True, text=True, timeout=600)
    print(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.skipif(shutil.which("node") is None or not (RUN / "manifest.json").exists(), reason="needs Node and the recording runs/tot")
def test_lines_of_the_land():
    """Rivers, ridges, lakes and roads look like land, not like the net of cells it was worked out on: tests/picture/land-lines.mjs."""
    p = subprocess.run(["node", ROOT / "tests/picture/land-lines.mjs", RUN], capture_output=True, text=True, timeout=600)
    print(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.skipif(shutil.which("node") is None or not (RUN / "manifest.json").exists(), reason="needs Node and the recording runs/tot")
def test_rivers_grew_by_themselves():
    """Great rivers do not run in square corners, nor out to sea on a finger of land: tests/picture/land-grown.mjs."""
    p = subprocess.run(["node", ROOT / "tests/picture/land-grown.mjs", RUN], capture_output=True, text=True, timeout=600)
    print(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.skipif(shutil.which("node") is None or not (RUN / "manifest.json").exists(), reason="needs Node and the recording runs/tot")
@pytest.mark.parametrize("part", ["rivers", "carved", "bridges"])
def test_water_runs_and_is_crossed(part):
    """Rivers wander and meet as water does (land-rivers), brooks begin on the open slope (land-carved), bridges are as long as their water is wide (land-bridges)."""
    p = subprocess.run(["node", ROOT / f"tests/picture/land-{part}.mjs", RUN], capture_output=True, text=True, timeout=600)
    print(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.skipif(shutil.which("node") is None or not (RUN / "manifest.json").exists(), reason="needs Node and the recording runs/tot")
def test_whole_land_hangs_together():
    """Every road comes into its towns, every great river to the sea, every landing to the water, and no river turns back beside itself: tests/picture/land-whole.mjs."""
    p = subprocess.run(["node", ROOT / "tests/picture/land-whole.mjs", RUN], capture_output=True, text=True, timeout=900)
    print(p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr
