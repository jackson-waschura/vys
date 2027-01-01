#!/usr/bin/env python
"""Pack the viewer and one recording into a folder that works as a claude.ai artifact (or on any static host).

    .venv/bin/python tools/build_artifact.py runs/x out/ [--title "..."] [--frames N] [--allow-missing]

The folder has index.html at its root and only relative addresses. Nothing is bundled or minified: each module stays a
file of its own, but `import 'three'` becomes a relative path, because an import map is one more thing that can fail in a
sandboxed frame. The build stops with an error when a file that something refers to is missing, when an address points to a
host the frame will not reach, or when the folder breaks a limit (256 files, 32 MB each, 64 MB in all).

Beside the folder it writes <out>.files.json, the list [{"as", "path"}] that a publishing tool wants.
"""
import argparse
import gzip
import hashlib
import html
import json
import posixpath
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COARSE, BED = 24 * 2**20, 160                                # bytes in memory for moments of all times; frames a river bed lasts
MAX_FILES, MAX_FILE, MAX_ALL, AIM = 256, 32 * 10**6, 64 * 10**6, 25 * 10**6
KINDS = {".html", ".js", ".css", ".json", ".bin", ".woff2", ".txt", ".png", ".jpg", ".svg"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
HOSTS = {"cdnjs.cloudflare.com", "cdn.jsdelivr.net", "unpkg.com", "fonts.googleapis.com", "fonts.gstatic.com"}
NOT_AN_ADDRESS = {"www.w3.org"}                              # names of XML dialects, never fetched
LEAVE_OUT = {"sim/kindling.wasm", "sim/try.html", "workbench.html", "js/machine/workbench.js"}      # the browser reads kindling.bin, the same program compressed; the pages are for a desk
SPARE = {"sim/kindling.wasm"}                                 # tried by simworker.js only when kindling.bin is not there
SEARCH = ("A planet simulator to explore: a small invented world whose peoples settle, trade, quarrel and build machines nobody designed. "
          "Turn and pinch the globe from orbit down to a single workshop, scrub through centuries, and read what happened and why. "
          "A new planet can also be grown and changed right in the page. It looks like dyed cloth by day and lamplight by night, "
          "and has a panel with frame times and errors for debugging. Similar to a god game or civilization sandbox.")


class Wrong(Exception):
    pass


# ---- the recording -------------------------------------------------------------------------------------------------------

def frames_of(raw, F, C, ns, np_, n):
    """Split an inflated chunk into (fields un-differenced, tables as bytes)."""
    import numpy as np
    out, o, prev = [], 0, None
    for _ in range(n):
        if o + F * C + 2 > len(raw):
            break
        f = np.frombuffer(raw, np.uint8, F * C, o).copy()
        if prev is not None:
            f += prev
        prev, t = f, o + F * C
        o = t
        for w in (ns, np_):
            o += 2 + int.from_bytes(raw[o:o + 2], "little") * w * 4
        if o > len(raw):
            break
        out.append((f, raw[t:o]))
    return out


def join(frames):
    out, prev = [], None
    for f, t in frames:
        out += [(f if prev is None else f - prev).tobytes(), t]
        prev = f
    return gzip.compress(b"".join(out), 9, mtime=0)


def coarse(m, out, F, C, ns, np_):
    """Moments spread over all of time, in two files: every chunk's first frame, then ones between them, as many as
    COARSE bytes hold. A reader has them early, so that dragging through centuries never waits for a chunk, and so that
    time can fly without reading everything it flies over. The chunks still hold these frames too."""
    per, n, size = m["frames_per_chunk"], m["n_frames"], F * C
    if n <= 3 * per or per % 4:
        return
    fine = next((e for e in (4, 8, 16, 32, 64) if e < per and per % e == 0 and (n // e + 2) * size <= COARSE), per)
    first = sorted({*range(0, n, per), n - 1})
    lists = [(per, first), (fine, [i for i in range(0, n, fine) if i not in set(first)])]
    got = {}
    for k, p in enumerate(m["chunks"]):
        raw = (out / p).read_bytes()
        fr = frames_of(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw, F, C, ns, np_, per)
        got.update({k * per + j: f for j, f in enumerate(fr) if (k * per + j) % fine == 0 or k * per + j == n - 1})
    m["coarse"] = []
    for i, (every, at) in enumerate(lists):
        if at:
            (out / f"coarse_{i}.bin").write_bytes(join([got[j] for j in at]))
            m["coarse"].append(dict(path=f"coarse_{i}.bin", every=every, frames=at))


def ground(m, src, C):
    """The recording writes a new terrain whenever the rivers of a year differ enough from the last, although the hills
    are the same; a river's bed lies where it runs over many years. Terrains with the same hills (no cell moved by more than
    10 m) are joined, up to BED frames, into one whose rivers are the mean over that time. Terrains marked `steady` have
    such rivers already and pass unchanged. Returns [(frame, bytes)]."""
    import numpy as np
    out, land = [], m["land"]
    ends = [x["frame"] for x in land[1:]] + [m["n_frames"]]
    for x, end in zip(land, ends):
        raw = (src / x["path"]).read_bytes()
        raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        if x.get("steady"):
            out.append(dict(frame=x["frame"], raw=raw))
            continue
        h, rest, river = np.frombuffer(raw, "<i2", C), raw[C * 2:C * 3], np.frombuffer(raw, np.uint8, C, C * 3).astype(float)
        w = max(1, end - x["frame"])
        last = out[-1] if out else None
        if last and "raw" not in last and x["frame"] - last["frame"] < BED and np.abs(h.astype(int) - last["h"]).max() <= 10:
            last["river"] += river * w
            last["w"] += w
        else:
            out.append(dict(frame=x["frame"], h=h, rest=rest, river=river * w, w=w))
    return [(x["frame"], x.get("raw") or x["h"].tobytes() + x["rest"] + np.round(x["river"] / x["w"]).astype(np.uint8).tobytes()) for x in out]


def recording(src, out, room, limit=None):
    """Copy what the manifest names. With more chunks than `room` files, neighbours are merged. Returns {name: bytes}."""
    if not (src / "manifest.json").is_file():
        raise Wrong(f"{src} holds no manifest.json, so it is not a recording")
    m = json.loads((src / "manifest.json").read_text())
    if m.get("version") != 1:
        raise Wrong("the recording is not manifest version 1")
    out.mkdir(parents=True)
    m.pop("live", None)
    per, n = m["frames_per_chunk"], m["n_frames"]
    if limit and limit < n:
        n = m["n_frames"] = limit
        m["land"] = [x for x in m["land"] if x["frame"] < n]
        m["summary"] = {k: v[:n] for k, v in m.get("summary", {}).items()}
        m["chunks"] = m["chunks"][:-(-n // per)]
    lost = [p for p in [*m["chunks"], *(x["path"] for x in m["land"])] if not (src / p).is_file()]
    if lost:
        raise Wrong(f"the recording names files that are not there: {', '.join(lost[:5])}")
    if -(-n // per) != len(m["chunks"]):
        raise Wrong(f"{n} frames need {-(-n // per)} chunks, the manifest lists {len(m['chunks'])}")
    if n % per:                                              # frames after the last one we announce are left behind
        last = m["chunks"][-1]
        trim = {last: n % per} if limit else {}
    else:
        trim = {}
    F, C, ns, np_ = len(m["fields"]), 6 * m["n_face"] ** 2, len(m["site_fields"]), len(m["person_fields"])
    lands = ground(m, src, C)
    k = 1
    while -(-len(m["chunks"]) // k) + len(lands) + 10 > room:
        k *= 2
        if k > 16:
            raise Wrong(f"{len(m['chunks'])} chunks and {len(lands)} terrains do not fit into {room} files even when merged")
    if k == 1 and not trim:
        for p in m["chunks"]:
            shutil.copyfile(src / p, out / Path(p).name)
        m["chunks"] = [Path(p).name for p in m["chunks"]]
    else:
        names = []
        for i in range(0, len(m["chunks"]), k):
            fr = []
            for p in m["chunks"][i:i + k]:
                raw = (src / p).read_bytes()
                fr += frames_of(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw, F, C, ns, np_, trim.get(p, per))
            names.append(f"chunk_{i // k:05d}.bin")
            (out / names[-1]).write_bytes(join(fr))
        m["chunks"], m["frames_per_chunk"] = names, per * k
    steady = {x["frame"] for x in m["land"] if x.get("steady")}
    m["land"] = []
    for frame, raw in lands:
        m["land"].append(dict(frame=frame, path=f"land_{frame:05d}.bin", **({"steady": True} if frame in steady else {})))
        (out / m["land"][-1]["path"]).write_bytes(gzip.compress(raw, 9, mtime=0))
    coarse(m, out, F, C, ns, np_)
    end = m.get("step0", 0) + n * m["steps_per_frame"]
    for name in ("events", "designs", "cast", "sites", "peoples", "why"):
        f = m.get(name, name + ".json")
        if not f or not (src / f).is_file():
            if name in ("events", "designs", "cast", "sites"):
                raise Wrong(f"the recording has no {name}.json")
            m[name] = None
            continue
        v = json.loads((src / f).read_text())
        if limit and name == "events":
            v = [e for e in v if e["step"] < end]
        (out / f"{name}.json").write_text(json.dumps(v, separators=(",", ":"), ensure_ascii=False))
        m[name] = f"{name}.json"
    (out / "manifest.json").write_text(json.dumps(m, separators=(",", ":"), ensure_ascii=False))
    return m, {p.name: p.stat().st_size for p in sorted(out.iterdir())}, k


def roads(out, minutes):
    """Find the roads of the packed recording once, so that no phone has to (viewer/js/land/book.js). Without node, or when it
    goes wrong, the viewer seeks them itself, only slowly. Returns what to say about it."""
    node = shutil.which("node")
    if not node:
        return "no node here, so the roads are not written down: a phone will need minutes to find them"
    r = subprocess.run([node, str(ROOT / "tools/bake_roads.mjs"), str(out), "--minutes", str(minutes)], capture_output=True, text=True)
    if r.returncode or not (out / "roads.bin").is_file():
        return f"the roads could not be written down: {(r.stderr or r.stdout).strip()[-300:]}"
    m = json.loads((out / "manifest.json").read_text())
    m["roads"] = "roads.bin"
    (out / "manifest.json").write_text(json.dumps(m, separators=(",", ":"), ensure_ascii=False))
    return "roads: " + r.stdout.strip().splitlines()[-1].split(": ", 1)[1]


def opening(out):
    """The first view, finished beforehand, so that the whole planet is there before the phone has built its land (tools/bake_opening.mjs)."""
    node = shutil.which("node")
    if not node:
        return "opening: without node it is not written down, and the phone makes it"
    r = subprocess.run([node, str(ROOT / "tools/bake_opening.mjs"), str(out)], capture_output=True, text=True)
    if r.returncode or not (out / "opening.bin").is_file():
        return f"opening: could not be written down: {(r.stderr or r.stdout).strip()[-300:]}"
    m = json.loads((out / "manifest.json").read_text())
    m["opening"] = "opening.bin"
    (out / "manifest.json").write_text(json.dumps(m, separators=(",", ":"), ensure_ascii=False))
    return "opening: " + r.stdout.strip().splitlines()[-1].split(": ", 1)[1]


def dyes(out):
    """Which colour each people has on the map, chosen from who lived beside whom (tools/bake_dyes.mjs). Without node the viewer chooses, less well."""
    node = shutil.which("node")
    if not node or not (out / "peoples.json").is_file():
        return "dyes: left to the viewer"
    r = subprocess.run([node, str(ROOT / "tools/bake_dyes.mjs"), str(out)], capture_output=True, text=True)
    if r.returncode:
        return f"dyes: left to the viewer, {r.stderr.strip()[-300:]}"
    m = json.loads((out / "manifest.json").read_text())
    m["dyes"] = json.loads(r.stdout)
    (out / "manifest.json").write_text(json.dumps(m, separators=(",", ":"), ensure_ascii=False))
    return f"dyes: chosen for {len(m['dyes'])} peoples"


# ---- the program -----------------------------------------------------------------------------------------------------------

def bare(code):
    """Source without comments, keeping strings, for looking for addresses and imports."""
    pat = re.compile(r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)|/\*.*?\*/|(?<![:\\/])//[^\n]*""", re.S)
    return pat.sub(lambda x: x.group(1) or " ", code)


def program(out):
    v = ROOT / "viewer"
    for p in sorted(v.rglob("*")):
        rel = p.relative_to(v).as_posix()
        if not p.is_file() or rel in LEAVE_OUT or rel == "index.html" or any(x.startswith(".") for x in p.relative_to(v).parts):
            continue
        to = rel + ".txt" if not p.suffix else rel
        if Path(to).suffix not in KINDS or (p.suffix == ".html"):
            raise Wrong(f"viewer/{rel} is not a kind of file for the page; add it to LEAVE_OUT if it is a test")
        (out / to).parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".js":
            up = posixpath.relpath("vendor/three.module.js", posixpath.dirname(to))
            up = up if up.startswith(".") else "./" + up
            s = re.sub(r"""(\bfrom\s*|\bimport\s*\(?\s*)(['"])three\2""", lambda x: f"{x[1]}{x[2]}{up}{x[2]}", p.read_text())
            (out / to).write_text(s)
        else:
            shutil.copyfile(p, out / to)
    if not (out / "sim/kindling.bin").is_file():
        raise Wrong("viewer/sim/kindling.bin is missing; tools/build_web_sim.py makes it")


def references(rel, code):
    """Files that a file asks for: [(path from the folder's root, how it is written)]. Raises on an address it may not use."""
    kind, c = Path(rel).suffix, code
    if kind == ".js":
        c = bare(code)
    elif kind == ".css":
        c = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    elif kind == ".html":
        c = re.sub(r"<!--.*?-->", " ", code, flags=re.S)
    for url in re.findall(r"""\b(?:https?|wss?)://[^\s'"`)<>\\]+""", c):
        host = re.sub(r"^\w+://([^/:?#]*).*", r"\1", url)
        if host not in HOSTS | NOT_AN_ADDRESS and "${" not in host:
            raise Wrong(f"{rel} points to {url}, which the frame will not reach")
    found = []
    if kind == ".js":
        found += re.findall(r"""\b(?:import|export)\s+(?:[\w*{}\s,$]+?\s+from\s+)?['"]([^'"]+)['"]""", c)
        found += re.findall(r"""\}\s*from\s*['"]([^'"]+)['"]""", c) + re.findall(r"""\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)""", c)
        found += [u for u in re.findall(r"""\bnew URL\(\s*['"]([^'"]+)['"]\s*,\s*import\.meta\.url""", c) if not u.endswith("/")]
        for t, var in re.findall(r"""\bimport\s*\(\s*`([^`$]*\$\{(\w+)\}[^`$]*)`""", c):            # for (const x of ['a', 'b']) import(`./${x}.js`)
            for lst in re.findall(r"const %s of \[([^\]]*)\]" % re.escape(var), c):
                found += [t.replace("${%s}" % var, n) for n in re.findall(r"""['"]([^'"]+)['"]""", lst)]
        if rel == "js/simworker.js":
            found += ["../sim/" + n for n in re.findall(r"""download\(\s*['"]([^'"]+)['"]""", c)]
    elif kind == ".css":
        found += re.findall(r"""url\(\s*['"]?([^'")]+)""", c) + re.findall(r"""@import\s+['"]([^'"]+)""", c)
    elif kind == ".html":
        c = re.sub(r"<script(?![^>]*\bsrc=)[^>]*>.*?</script>", " ", c, flags=re.S)
        found += re.findall(r"""<(?:script|link|img|source|iframe)\b[^>]*?\b(?:src|href)\s*=\s*["']([^"']+)""", c)
    got = []
    for u in dict.fromkeys(found):
        if re.match(r"(data|blob):|#", u) or u.startswith(tuple("https://" + h for h in HOSTS)):
            continue
        if u.startswith("/") or re.match(r"\w+:", u):
            raise Wrong(f"{rel} asks for {u}; only relative addresses work in the frame")
        if kind == ".js" and not u.startswith("."):
            raise Wrong(f"{rel} imports '{u}', a bare name that no browser resolves without an import map")
        path = posixpath.normpath(posixpath.join(posixpath.dirname(rel), u.split("?")[0].split("#")[0]))
        if path.startswith(".."):
            raise Wrong(f"{rel} asks for {u}, which lies outside the folder")
        got.append((path, u))
    return got


def check(out, allow=False):
    """Every reference resolves inside the folder; names, kinds, counts and sizes fit the host. Returns notes."""
    files, notes = {p.relative_to(out).as_posix(): p for p in sorted(out.rglob("*")) if p.is_file()}, []
    for rel, p in files.items():
        if p.suffix not in KINDS or not all(NAME.fullmatch(x) for x in rel.split("/")):
            raise Wrong(f"{rel}: not a name or kind of file for a static host")
        if p.suffix in (".js", ".css", ".html"):
            for path, u in references(rel, p.read_text()):
                if path not in files and path not in SPARE:
                    s = f"{rel} asks for {u}, which is not in the folder"
                    if not allow:
                        raise Wrong(s)
                    notes.append(s)
    size = sum(p.stat().st_size for p in files.values())
    big = [r for r, p in files.items() if p.stat().st_size > MAX_FILE]
    if len(files) > MAX_FILES:
        raise Wrong(f"{len(files)} files; {MAX_FILES} are allowed")
    if big:
        raise Wrong(f"larger than {MAX_FILE // 10**6} MB: {', '.join(big)}")
    if size > MAX_ALL:
        raise Wrong(f"{size / 1e6:.1f} MB in all; {MAX_ALL // 10**6} are allowed. --frames N keeps only the first N frames")
    if size > AIM:
        notes.append(f"{size / 1e6:.1f} MB is more than the {AIM // 10**6} MB aimed for")
    return files, size, notes


def names_in(source, const):
    x = re.search(r"export const %s = \[([^\]]*)\]" % const, source)
    if not x:
        raise Wrong(f"viewer/js/app.js no longer lists {const}")
    return re.findall(r"'(\w+)'", x[1])


def start_set(out, seeds):
    """Modules the page loads on its way to the first complete picture, in the order they are found."""
    todo, seen = list(seeds), []
    while todo:
        rel = todo.pop(0)
        if rel in seen or not (out / rel).is_file():
            continue
        seen.append(rel)
        todo += [p for p, u in references(rel, (out / rel).read_text()) if p.endswith(".js") and p.startswith(("js/", "vendor/")) and p != "js/simworker.js"]
    return seen


def index(out, title, sizes):
    app = (out / "js/app.js").read_text()
    want = [f"layers/{n}" for n in names_in(app, "LAYERS")] + [f"ui/{n}" for n in names_in(app, "PANELS")]
    have = [n for n in want if (out / f"js/{n}.js").is_file()]
    mods = start_set(out, ["js/main.js", *(f"js/{n}.js" for n in have)])
    code = {r: (out / r).stat().st_size for r in mods}
    stamp = hashlib.sha256(b"".join((out / r).read_bytes() for r in sorted(code))).hexdigest()[:8]
    page = dict(recording="./recording/", build=f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC, {stamp}", modules=have, sizes=sizes, code=code)
    s = (ROOT / "viewer/index.html").read_text()
    s, a = re.subn(r"\A\s*<!doctype html>", "<!DOCTYPE html>", s, flags=re.I)
    s, b = re.subn(r"\n<script type=\"importmap\">.*?</script>", "", s, flags=re.S)
    s, c = re.subn(r"<title>.*?</title>", lambda _: f'<title>{html.escape(title)}</title>\n<meta name="claude:search" content="{html.escape(SEARCH)}">', s, count=1)
    s, d = re.subn(r"\n<link rel=\"modulepreload\"[^>]*>", "", s)
    data = json.dumps(page, separators=(",", ":")).replace("<", "\\u003c")
    links = "\n".join(f'<link rel="modulepreload" href="{r}">' for r in mods)
    s, e = re.subn(r"</head>", lambda _: links + "\n</head>", s, count=1)
    s, f = re.subn(r"\n<style>", lambda _: f"\n<script>window.KINDLING = {data};</script>\n<style>", s, count=1)
    if not (a and b and c and e and f):
        raise Wrong(f"viewer/index.html has changed shape; the builder no longer knows its way around it {(a, b, c, d, e, f)}")
    for need in ('<meta charset="utf-8">', "width=device-width"):
        if need not in s:
            raise Wrong(f"index.html lacks {need}")
    if "importmap" in s:
        raise Wrong("an import map is left in index.html")
    (out / "index.html").write_text(s)
    return [n for n in want if n not in have]


def build(src, out, title="Kindling", frames=None, allow=False, bake=0):
    """bake: minutes at most for finding the roads; 0 leaves that to the viewer."""
    src, out = Path(src).resolve(), Path(out).resolve()
    if out.exists():
        if any(out.iterdir()) and not (out / "index.html").is_file():
            raise Wrong(f"{out} has other things in it; choose an empty or new folder")
        if ROOT == out or out in ROOT.parents or ROOT / "viewer" == out:
            raise Wrong("not over the source")
    fresh = out.with_name(out.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    try:
        program(fresh)
        n = sum(p.is_file() for p in fresh.rglob("*"))
        m, sizes, merged = recording(src, fresh / "recording", MAX_FILES - n - 3, frames)          # besides these: index.html, roads.bin, opening.bin
        said = roads(fresh / "recording", bake) if bake else "the roads are not written down"
        dyed, opened = dyes(fresh / "recording"), opening(fresh / "recording")
        sizes = {p.name: p.stat().st_size for p in sorted((fresh / "recording").iterdir())}
        absent = index(fresh, title, sizes)
        files, size, notes = check(fresh, allow)
    except BaseException:
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    shutil.rmtree(out, ignore_errors=True)
    fresh.rename(out)
    listing = [{"as": r, "path": str(out / r)} for r in files]
    out.with_name(out.name + ".files.json").write_text(json.dumps(listing, indent=1))
    if absent:
        notes.append(f"not written yet, so left out: {', '.join(absent)}")
    notes += [said, dyed, opened]
    if merged > 1:
        notes.append(f"{merged} chunks were merged into each file to keep the count down")
    return dict(files=len(files), bytes=size, notes=notes, manifest=m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--title", default="Kindling")
    ap.add_argument("--frames", type=int, help="keep only the first N frames")
    ap.add_argument("--allow-missing", action="store_true", help="missing files are notes, not errors (while parts are still being written)")
    ap.add_argument("--bake", type=float, default=90, metavar="MINUTES", help="time allowed for finding the roads beforehand (0: do not)")
    a = ap.parse_args()
    try:
        r = build(a.recording, a.out, a.title, a.frames, a.allow_missing, a.bake)
    except Wrong as e:
        sys.exit(f"not built: {e}")
    print(f"{a.out}: {r['files']} files, {r['bytes'] / 1e6:.1f} MB; {r['manifest']['title']}, {r['manifest']['n_frames']} frames")
    for n in r["notes"]:
        print("note:", n)


if __name__ == "__main__":
    main()
