"""tools/build_artifact.py makes a folder that a static host can serve, and refuses to make a broken one."""
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_artifact as B  # noqa: E402


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    d = tmp_path_factory.mktemp("rec") / "r"
    subprocess.run([sys.executable, ROOT / "tools/fake_recording.py", "--out", d, "--n-face", "24", "--frames", "120"], check=True, capture_output=True)
    return d


@pytest.fixture(scope="module")
def built(rec, tmp_path_factory):
    out = tmp_path_factory.mktemp("art") / "page"
    return out, B.build(rec, out, title="A <test>", allow=True)          # other parts of the viewer may still be on their way


def test_limits_and_contents(built):
    out, r = built
    files = [p for p in out.rglob("*") if p.is_file()]
    assert len(files) == r["files"] <= 256 and sum(p.stat().st_size for p in files) == r["bytes"] < 25e6
    assert not (out / "sim/kindling.wasm").exists() and (out / "sim/kindling.bin").is_file()
    assert not list(out.rglob("try.html")) and not (out / "recording/check.json").exists()
    listing = json.loads(out.with_name(out.name + ".files.json").read_text())
    assert {x["as"] for x in listing} == {p.relative_to(out).as_posix() for p in files}


def test_index(built):
    s = (built[0] / "index.html").read_text()
    assert s.startswith("<!DOCTYPE html>")
    assert re.search(r'<title>A &lt;test&gt;</title>\n<meta name="claude:search" content="([^"]+)">', s)
    assert len(B.SEARCH) < 600 and 2 <= B.SEARCH.count(". ") + 1 <= 5
    assert "width=device-width" in s and "importmap" not in s
    page = json.loads(re.search(r"window\.KINDLING = (\{.*?\});</script>", s)[1])
    for f, n in page["code"].items():
        assert (built[0] / f).stat().st_size == n
    for f, n in page["sizes"].items():
        assert (built[0] / "recording" / f).stat().st_size == n
    assert "layers/globe" in page["modules"]


def test_no_bare_import(built):
    for p in built[0].rglob("*.js"):
        assert not re.search(r"""from\s*['"]three['"]""", p.read_text()), p


def frames(d):
    m = json.loads((d / "manifest.json").read_text())
    out = []
    for c in m["chunks"]:
        out += B.frames_of(gzip.decompress((d / c).read_bytes()), len(m["fields"]), 6 * m["n_face"] ** 2, len(m["site_fields"]), len(m["person_fields"]), m["frames_per_chunk"])
    return m, out


@pytest.mark.parametrize("room,limit,count", [(15, None, 120), (99, 37, 37), (14, 101, 101)])
def test_merging_and_cutting_keep_every_byte(rec, tmp_path, room, limit, count):
    m, sizes, k = B.recording(rec, tmp_path / "x", room, limit)
    a, b = frames(rec)[1], frames(tmp_path / "x")[1]
    assert len(b) == count == m["n_frames"] == len(m["summary"]["pop"]) and len(sizes) <= room
    assert all((x[0] == y[0]).all() and x[1] == y[1] for x, y in zip(a, b))
    assert (k > 1) == (room < 20 or limit is None)


@pytest.mark.parametrize("name,text,why", [
    ("js/a.js", "import './gone.js';", "not in the folder"),
    ("js/a.js", "const u = new URL('./gone.bin', import.meta.url);", "not in the folder"),
    ("js/a.js", "for (const x of ['gone']) import(`./${x}.js`);", "not in the folder"),
    ("js/a.js", "import x from 'lodash';", "bare name"),
    ("js/a.js", "fetch('https://example.com/x.json');", "example.com"),
    ("js/a.js", "import '../../outside.js';", "outside the folder"),
    ("a.css", "@font-face { src: url(gone.woff2); }", "not in the folder"),
    ("a.css", "@import 'https://example.org/x.css';", "example.org"),
    ("a.html", '<img src="/root.png">', "relative"),
    ("a.exe", "", "static host"),
    ("a b.js", "", "static host")])
def test_refuses(tmp_path, name, text, why):
    p = tmp_path / name
    p.parent.mkdir(exist_ok=True)
    p.write_text(text)
    with pytest.raises(B.Wrong, match=why):
        B.check(tmp_path)


def test_accepts(tmp_path):
    (tmp_path / "a.js").write_text("// see https://example.com\nimport 'https://cdn.jsdelivr.net/npm/x@1/x.js'; const ns = 'http://www.w3.org/2000/svg';\nimport './b.js';")
    (tmp_path / "b.js").write_text("export const s = 'no // comment';")
    assert len(B.check(tmp_path)[0]) == 2


def test_too_many_files(tmp_path):
    for i in range(257):
        (tmp_path / f"{i}.txt").write_text("")
    with pytest.raises(B.Wrong, match="257 files"):
        B.check(tmp_path)


def test_leaves_other_folders_alone(rec, tmp_path):
    (tmp_path / "mine.txt").write_text("keep")
    with pytest.raises(B.Wrong, match="other things"):
        B.build(rec, tmp_path, allow=True)
    assert (tmp_path / "mine.txt").read_text() == "keep"


# ---- agreements that other work on viewer/ could break without noticing (end of docs/CONTRACTS.md) ----

VIEWER = {p.relative_to(ROOT / "viewer/js").as_posix(): p.read_text() for p in (ROOT / "viewer/js").rglob("*.js")}


def test_only_data_reads_a_simulated_planet():
    code = {k: B.bare(s) for k, s in VIEWER.items()}
    assert [k for k, s in code.items() if re.search(r"\bnew Sim\(|sim/client\.js", s)] == ["data.js"], "a second reader of the simulation; use bus 'open' {url: 'sim:'}"
    assert not [k for k, s in code.items() if re.search(r"Data\.prototype|new Data\(", s) and k != "app.js"]
    assert "'sim:'" in code["data.js"] and "bus.on('open'" in code["main.js"]


def test_no_page_reload_from_panels():
    """In the artifact frame a reload may fail, and it loses the planet. main.js swaps the app instead."""
    n = {k: B.bare(s).count("location.reload") for k, s in VIEWER.items()}
    assert n.pop("ui/setup.js") <= 1                     # after asking a live server for a new planet, never in the artifact
    assert not any(n.values()), n


def test_debug_panel_is_whole():
    s, page = VIEWER["ui/debug.js"], (ROOT / "viewer/index.html").read_text()
    for f in ("export function create", "export async function open", "export function report", "id: 'debug'", "__klog", "Copy report", "switchLayer", "setQuality", "app.pace", "data.times", "weigh(", "simState"):
        assert f in s, f"ui/debug.js lost {f}"
    assert "'debug'" in VIEWER["ui/timeline.js"] and "#debug" in VIEWER["main.js"]
    # errors are caught before anything is loaded
    first = page.index("window.__klog =")
    assert first < page.index("js/main.js") and first < page.index("importmap")
    for f in ("unhandledrejection", "addEventListener('error'", "'warn'", "K.fatal", "touch-action: pan-x pan-y"):
        assert f in page, f"index.html lost {f}"
    assert "onShaderError" in VIEWER["app.js"] and "contextlost" in VIEWER["app.js"]


def test_coarse_files_hold_the_very_same_frames(built):
    d = built[0] / "recording"
    m = json.loads((d / "manifest.json").read_text())
    F, C, ns, np_ = len(m["fields"]), 6 * m["n_face"] ** 2, len(m["site_fields"]), len(m["person_fields"])
    every = []
    for k, p in enumerate(m["chunks"]):
        every += B.frames_of(gzip.decompress((d / p).read_bytes()), F, C, ns, np_, m["frames_per_chunk"])
    at = []
    for c in m["coarse"]:
        fr = B.frames_of(gzip.decompress((d / c["path"]).read_bytes()), F, C, ns, np_, len(c["frames"]))
        assert len(fr) == len(c["frames"])
        for i, f in zip(c["frames"], fr):
            assert (f[0] == every[i][0]).all() and f[1] == every[i][1]
        at += c["frames"]
        assert set(at) >= set(range(0, m["n_frames"], c["every"]))
    assert len(at) == len(set(at))


def test_terrains_with_the_same_hills_are_joined(tmp_path):
    import numpy as np
    C, land = 6, []
    for i, (h, river) in enumerate([(100, 0), (104, 90), (200, 50), (200, 50)]):
        (tmp_path / f"l{i}").write_bytes(np.full(C, h, "<i2").tobytes() + bytes([7]) * C + bytes([river]) * C)
        land.append(dict(frame=[0, 4, 12, 180][i], path=f"l{i}"))
    got = B.ground(dict(land=land, n_frames=200), tmp_path, C)
    assert [f for f, _ in got] == [0, 12, 180]                       # the last one: a river bed is redrawn after BED frames
    assert got[0][1] == np.full(C, 100, "<i2").tobytes() + bytes([7]) * C + bytes([60]) * C      # 4 frames of 0, 8 of 90
