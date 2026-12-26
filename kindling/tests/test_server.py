import asyncio
import gzip
import json
import socket
import threading
import time
import numpy as np
import pytest
from aiohttp import WSMsgType, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
from kindling.core.config import Cfg
from kindling.server import Backend, Live, make_app
from kindling.server.app import BadMessage, Client, host_name, is_known_host, parse
from kindling.server.__main__ import main


class FakeRecorder:
    """Writes just enough of a recording: a manifest and one chunk per four frames."""

    def __init__(self, d, seed, on_frame, frames=1, log=()):
        self.dir, self.seed, self.on_frame, self.step0 = d, seed, on_frame, 0
        self.n_frames, self.actions, self.planned, self.closed = frames, list(log), [], False
        self.write()

    step = property(lambda s: (s.n_frames - 1) * 13)
    world = property(lambda s: {"step": s.step})

    def put(self, name, data):
        (self.dir / "part").write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
        (self.dir / "part").replace(self.dir / name)

    def write(self):
        for c in range((self.n_frames + 3) // 4):
            self.put(f"chunk_{c:05d}.bin", gzip.compress(bytes([self.seed % 256, c]) * 500, mtime=0))
        self.put("land_00000.bin", gzip.compress(b"land"))
        self.put("events.json", [{"id": 0, "causes": []}])
        self.put("actions.json", self.actions)
        self.put("manifest.json", {"version": 1, "seed": self.seed, "n_frames": self.n_frames, "title": "T"})

    def run_frames(self, n):
        for _ in range(n):
            assert not self.closed
            if self.planned and self.planned[0][0] <= self.step:
                if self.planned.pop(0)[1]["type"] == "refuse":
                    raise Refused("too late for that")
            self.n_frames += 1
            self.write()
            self.on_frame(self.n_frames)

    def act(self, a):
        if a["type"] == "refuse":
            raise Refused("nobody alive has the number 3")
        if a["type"] == "crash":
            raise RuntimeError("boom")
        self.actions.append([self.step, a])

    def schedule(self, step, a):
        self.planned.append((step, a))

    def flush(self):
        pass

    def close(self):
        self.closed = True


class Refused(ValueError):
    pass


class FakeBackend:
    refusal, cfg = (ValueError,), Cfg(4, 64, 8, 8, 8, 4)

    def __init__(self, hold=None):
        self.recs, self.hold, self.warmed = [], hold, 0

    is_bad_action = staticmethod(lambda e: isinstance(e, Refused))

    def _keep(self, r):
        self.recs.append(r)
        return r

    def causes(self, c):
        if "colour" in (c or {}):
            raise ValueError("unknown cause 'colour'")
        return c or {}

    def grow(self, seed, causes, d, on_frame, **_):
        if self.hold:
            self.hold.wait(20)
        if seed == 666:
            raise RuntimeError("no such planet")
        return self._keep(FakeRecorder(d, seed, on_frame))

    def resume(self, d, on_frame, **_):
        m = json.loads((d / "manifest.json").read_text())
        return self._keep(FakeRecorder(d, m["seed"], on_frame, m["n_frames"]))

    def branch(self, old, step, action, d, on_frame, **_):
        if action["type"] == "refuse":
            raise Refused("nobody alive has the number 3")
        seed = json.loads((old / "manifest.json").read_text())["seed"]
        return self._keep(FakeRecorder(d, seed, on_frame, step // 13 + 1, [[step, action]]))

    def clean(self, a, n_cells):
        if "type" not in a:
            raise ValueError("unknown action")
        return {k: v for k, v in a.items() if k != "odd"}, [k for k in a if k == "odd"]

    def catalogue(self):
        return {"actions": [], "causes": {}}

    def drafts(self, key, n):
        return [{"seed": key + i, "text": "x"} for i in range(n)]

    def why(self, run_dir, event, progress):
        progress(.5, "half way")
        return {"text": "because", "bad": float("nan")}

    def world_at(self, run_dir, step):
        return {"step": step}

    def detail(self, w, run_dir, cell, radius_km):
        return {"step": w["step"], "cell": cell}

    def json(self, p):
        return json.loads(p.read_text()) if p.is_file() else None

    def warm(self, cfg):
        self.warmed += 1


class Talk:
    """A browser: sends, and waits for the first message that fits."""

    def __init__(self, client, ws):
        self.client, self.ws, self.seen = client, ws, []

    async def say(self, **m):
        await self.ws.send_str(json.dumps(m))

    async def hear(self, *keys, ok=lambda m: True, s=10):
        async def look():
            while True:
                m = await self.ws.receive()
                assert m.type == WSMsgType.TEXT, m
                m = json.loads(m.data)
                self.seen.append(m)
                if all(k in m for k in keys) and ok(m):
                    return m
        return await asyncio.wait_for(look(), s)


def visit(tmp_path, story, backend=None, first=("new", {"seed": 7}), **kw):
    (tmp_path / "viewer" / "js").mkdir(parents=True, exist_ok=True)
    (tmp_path / "viewer" / "index.html").write_text("<p>hello")
    (tmp_path / "viewer" / "js" / "main.js").write_text("export {}")
    (tmp_path / "secret.txt").write_text("secret")

    async def go():
        b = backend or FakeBackend()
        live = Live(b, tmp_path / "runs", **{"speed": 200., **kw})
        async with TestClient(TestServer(make_app(live, viewer_dir=tmp_path / "viewer", first=first, patience=5))) as c:
            async with c.ws_connect("/live") as ws:
                await story(Talk(c, ws), live, b)
        assert not live._thread.is_alive() and all(r.closed for r in getattr(b, 'recs', [])), "a recording was left open"
    asyncio.run(go())


def test_files_and_types(tmp_path):
    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 1)
        r = await t.client.get("/")
        assert r.status == 200 and r.content_type == "text/html" and "hello" in await r.text()
        r = await t.client.get("/js/main.js")
        assert r.content_type == "text/javascript" and r.headers["X-Content-Type-Options"] == "nosniff"
        r = await t.client.get("/recording/manifest.json")
        m = await r.json()
        assert m["live"] is True and m["version"] == 1 and m["seed"] == 7
        assert (await t.client.head("/recording/manifest.json")).status == 200
        r = await t.client.get("/recording/chunk_00000.bin", headers={"Accept-Encoding": "gzip"}, auto_decompress=False)
        raw = await r.read()
        assert r.content_type == "application/octet-stream" and "Content-Encoding" not in r.headers
        assert raw[:2] == b"\x1f\x8b" and gzip.decompress(raw) == b"\x07\0" * 500 and r.headers["Cache-Control"] == "no-cache"
        again = await t.client.get("/recording/land_00000.bin")
        assert (await t.client.get("/recording/land_00000.bin", headers={"If-None-Match": again.headers["ETag"]})).status in (200, 304)
        assert (await t.client.get("/runs/seed7/events.json")).status == 200
        runs = await (await t.client.get("/api/runs")).json()
        assert runs[0]["run"] == "seed7" and runs[0]["now"]
        assert (await t.client.get("/api/actions")).status == 200
        assert (await (await t.client.get("/api/state")).json())["run"] == "seed7"
    visit(tmp_path, story)


def test_nothing_outside_is_served(tmp_path):
    async def story(t, live, b):
        await t.hear("frame")
        (tmp_path / "viewer" / ".env").write_text("x")
        (tmp_path / "viewer" / "link.txt").symlink_to(tmp_path / "secret.txt")
        (live.run_dir / "ckpt").mkdir()
        (live.run_dir / "ckpt" / "000000000.npz").write_text("x")
        port = t.client.server.port
        for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/js/..%2f..%2fsecret.txt", "/js/%2e%2e/%2e%2e/secret.txt",
                     "//etc/passwd", "/%2fetc/passwd", "/.env", "/link.txt", "/js", "/recording/..%2f..%2f..%2fsecret.txt", "/recording/run.json",
                     "/recording/ckpt%2f000000000.npz", "/runs/..%2f/secret.txt", "/runs/%2e%2e/secret.txt", "/runs/seed7/ckpt%2f000000000.npz",
                     "/runs/seed7/secret.txt", "/js/main.js%00", "/..%5csecret.txt"):
            # a raw request, so that no client tidies the path up first
            rd, wr = await asyncio.open_connection("127.0.0.1", port)
            wr.write(f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode())
            answer = await rd.read()
            wr.close()
            assert answer.split(b" ")[1] in (b"404", b"400", b"403"), (path, answer[:80])
            assert b"secret\n" not in answer and not answer.endswith(b"secret")
    visit(tmp_path, story)


def test_other_web_pages_are_kept_out(tmp_path):
    async def story(t, live, b):
        own = f"http://127.0.0.1:{t.client.server.port}"
        for origin, host in (("http://evil.example", None), ("null", None), (own, "evil.example")):
            with pytest.raises(WSServerHandshakeError):
                await t.client.ws_connect("/live", headers={"Origin": origin, **({"Host": host} if host else {})})
        async with t.client.ws_connect("/recording/live", headers={"Origin": own}) as ws:
            assert "status" in json.loads((await ws.receive()).data)
        assert (await t.client.get("/api/state", headers={"Host": "rebound.example"})).status == 403
    visit(tmp_path, story)
    assert [host_name(x) for x in ("a:80", "[::1]:80", "LocalHost", "")] == ["a", "::1", "localhost", ""]
    assert is_known_host("127.0.0.1", ()) and is_known_host("::1", ()) and not is_known_host("192.168.1.5", ())
    assert is_known_host("192.168.1.5", ("me",)) and is_known_host("me", ("me",)) and not is_known_host("you", ("me",))


def test_pace_and_pause(tmp_path):
    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 3)
        await t.say(pause=True)
        await t.hear("status", ok=lambda m: m["status"]["paused"])
        n = b.recs[0].n_frames
        await asyncio.sleep(.3)
        assert b.recs[0].n_frames == n
        await t.say(speed=20)
        await t.say(pause=False)
        t0 = time.monotonic()
        await asyncio.sleep(1)
        got, dt = b.recs[0].n_frames - n, time.monotonic() - t0
        assert .4 * 20 * dt < got <= 20 * dt + 13              # never ahead of the pace by more than its half second
        await t.say(speed=None)
        await t.hear("status", ok=lambda m: m["status"]["speed"] is None)
        assert b.warmed == 1
    visit(tmp_path, story)


def test_the_first_slow_season_is_announced(tmp_path):
    async def story(t, live, b):
        assert "motion" in (await t.hear("status", ok=lambda m: "motion" in (m["status"]["busy"] or "")))["status"]["busy"]
        await t.hear("status", ok=lambda m: m["status"]["busy"] is None)
        n = len(t.seen)
        await t.hear("frame", ok=lambda m: m["frame"] >= 6)
        assert not any("motion" in str(m) for m in t.seen[n:])              # once only
    gate = threading.Event()
    threading.Timer(.5, gate.set).start()
    visit(tmp_path, story, FakeBackend(gate))


def test_stops_after_the_years_asked_for(tmp_path):
    async def story(t, live, b):
        await t.hear("notice")
        assert b.recs[0].n_frames == 9 and live.paused
    visit(tmp_path, story, until_frames=8)


def test_god_now_later_and_before(tmp_path):
    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 9)
        await t.say(god={"type": "raise", "odd": 1}, at_step=None, re="a")
        m = await t.hear("god")
        assert m["god"] == {"type": "raise"} and m["ignored"] == ["odd"] and m["re"] == "a"
        await t.say(pause=True)
        await t.hear("status", ok=lambda m: m["status"]["paused"])
        n = b.recs[0].n_frames
        await t.say(god={"type": "meteor"})                        # while paused, one season shows what it did
        await t.hear("frame", ok=lambda m: m["frame"] == n)
        assert b.recs[0].n_frames == n + 1
        await t.say(god={"type": "quake"}, at_step=n * 13 + 40)
        assert (await t.hear("god"))["planned"]
        old = await (await t.client.get("/recording/chunk_00001.bin")).read()
        await t.say(god={"type": "strike"}, at_step=5 * 13 + 4)
        m = await t.hear("branch")
        assert m["branch"] == {"of": "seed7", "step": 69, "frame": 5} and m["run"] == "seed7-b"
        assert (await t.hear("frame"))["frame"] == 5 and (await t.hear("frame"))["frame"] == 6
        await t.hear("status", ok=lambda m: not m["status"]["busy"])
        assert b.recs[0].closed and not b.recs[1].closed
        m = await (await t.client.get("/recording/manifest.json")).json()
        assert m["n_frames"] == 7
        assert (await t.client.get("/recording/chunk_00002.bin")).status == 404      # the old future is not reachable here
        assert await (await t.client.get("/runs/seed7/chunk_00001.bin")).read() == old and (await t.client.get("/runs/seed7/chunk_00002.bin")).status == 200
        await t.say(god={"type": "strike"}, at_step=13)
        assert (await t.hear("branch"))["run"] == "seed7-b-2"
        await t.say(open="seed7")
        assert (await t.hear("opened"))["run"] == "seed7"
        assert (await t.hear("frame", ok=lambda m: m["frame"] > 0))["frame"] == n
    visit(tmp_path, story)


def test_refusals_leave_the_planet_running(tmp_path):
    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 9)
        await t.say(god={"type": "refuse"}, re=5)
        m = await t.hear("error")
        assert "nobody alive" in m["error"] and m["re"] == 5 and m["about"] == "god"
        await t.say(god={"type": "refuse"}, at_step=30)
        assert "nobody alive" in (await t.hear("error"))["error"]
        assert not (tmp_path / "runs" / "seed7-b").exists() and live.run_dir.name == "seed7"
        await t.say(god={"type": "crash"})
        assert "boom" in (await t.hear("error"))["error"]
        await t.say(god={"type": "refuse"}, at_step=b.recs[0].step + 13 * 40)
        await t.hear("god")
        assert (await t.hear("notice"))["notice"] == "too late for that"
        await t.say(new={"seed": 1, "causes": {"colour": 3}})
        assert "colour" in (await t.hear("error"))["error"]
        await t.say(new={"seed": 666})
        assert "no such planet" in (await t.hear("error"))["error"]
        assert not (tmp_path / "runs" / "seed666").exists()
        n = b.recs[0].n_frames
        await t.hear("frame", ok=lambda m: m["frame"] > n + 3)
        await t.say(new={"seed": 8, "causes": {"tilt": 40}})
        assert (await t.hear("new"))["run"] == "seed8" and (await t.hear("frame"))["frame"] == 0
    visit(tmp_path, story)


def test_a_broken_simulation_says_so_and_a_new_planet_helps(tmp_path):
    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 2)
        b.recs[0].run_frames = lambda n: 1 / 0
        assert "ZeroDivision" in (await t.hear("error"))["error"]
        assert (await t.client.get("/recording/manifest.json")).status == 200
        await t.say(new={"seed": 8})
        await t.hear("frame", ok=lambda m: m["frame"] >= 2)
    visit(tmp_path, story)


def test_questions(tmp_path):
    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 5)
        await t.say(why=0, re=1)
        m = await t.hear("thinking")
        assert m["thinking"]["share"] == .5 and "re" not in m                 # a tag would look like the answer itself
        m = await t.hear("why")
        assert m["why"]["text"] == "because" and m["why"]["id"] == 0 and m["why"]["bad"] is None and m["re"] == 1
        await t.say(detail={"step": 20, "cell": 5, "radius_km": 12})
        assert (await t.hear("detail"))["detail"] == {"step": 20, "cell": 5}
        await t.say(detail={"step": None, "cell": 5})
        assert (await t.hear("detail"))["detail"]["step"] >= 65
        await t.say(drafts={"key": 3, "n": 2})
        assert [d["seed"] for d in (await t.hear("drafts"))["drafts"]] == [3, 4]
        assert live._asked == 0
    visit(tmp_path, story)


def test_early_viewers_wait_for_the_first_planet(tmp_path):
    gate = threading.Event()

    async def story(t, live, b):
        ask = asyncio.ensure_future(t.client.get("/recording/manifest.json"))
        await asyncio.sleep(.3)
        assert not ask.done()
        gate.set()
        assert (await ask).status == 200
    visit(tmp_path, story, FakeBackend(gate))


def test_a_planet_that_cannot_be_made(tmp_path):
    async def story(t, live, b):
        await t.hear("error", ok=lambda m: "no such planet" in m["error"]) if live.error is None else None
        r = await t.client.get("/recording/manifest.json")
        assert r.status == 503 and "no such planet" in await r.text()
    visit(tmp_path, story, first=("new", {"seed": 666}))


def test_bad_messages_do_no_harm(tmp_path):
    async def story(t, live, b):
        for text in ("", "{", "[]", "3", '{"god": {"type": "raise"}, "pause": true}', "[" * 30000, '{"speed": NaN}'):
            await t.ws.send_str(text)
            assert (await t.hear("error"))["error"]
        await t.ws.send_bytes(b"\0")
        assert "text" in (await t.hear("error"))["error"]
        for _ in range(80):
            await t.say(why=-1)
        await t.hear("error", ok=lambda m: "slow down" in m["error"])
        async with t.client.ws_connect("/live") as ws:
            await ws.send_str('{"god": "' + "x" * 70000 + '"}')
            while (m := await ws.receive()).type == WSMsgType.TEXT:
                pass
            assert m.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR)
        await t.hear("frame")                                       # the first viewer is still served
    visit(tmp_path, story)


@pytest.mark.parametrize("m, says", [
    ({"speed": 0}, "speed"), ({"speed": True}, "speed"), ({"pause": 1}, "pause"), ({"new": {}}, "seed"), ({"new": {"seed": -1}}, "seed"),
    ({"new": {"seed": 1, "causes": []}, "x": 1}, "exactly"), ({"new": {"seed": 1, "causes": [3]}}, "causes"), ({"new": {"seed": 1, "tier": "full"}}, "tier"),
    ({"open": "../x"}, "open"), ({"open": 3}, "open"), ({"why": "1"}, "why"), ({"detail": {"cell": 96}}, "cell"), ({"detail": {"cell": 1, "radius_km": 1e9}}, "radius"),
    ({"god": []}, "god"), ({"god": {}, "at_step": -1}, "at_step"), ({"god": {}, "at_step": 1.5}, "at_step"), ({"pause": True, "at_step": 1}, "exactly"),
    ({"drafts": {"n": 1000}}, "'n'"), ({"re": [1], "why": 1}, "'re'"), ({}, "exactly")])
def test_parse_refuses(m, says):
    with pytest.raises(BadMessage, match=says):
        parse(json.dumps(m), 96)


def test_a_slow_viewer_skips_frames_but_never_a_rewind():
    class Ws:
        closed = False

    async def go():
        c = Client(Ws())
        for m in ({"frame": 1}, {"frame": 2}, {"frame": 9}, {"frame": 4}, {"frame": 5}, {"notice": "x"}, {"frame": 6}):
            c.put(m)
        assert list(c.out) == [{"frame": 9}, {"frame": 4}, {"frame": 5}, {"notice": "x"}, {"frame": 6}]
    asyncio.run(go())


def test_command_line_says_no(capsys):
    for bad in (["--seed", "-1"], ["--speed", "0"], ["--cause", "tilt"], ["--resume", "../x"], ["--resume", "nothing-here"]):
        with pytest.raises(SystemExit):
            main(bad)
    assert "nothing-here" in capsys.readouterr().err
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(SystemExit):
            main(["--port", str(s.getsockname()[1])])
    assert "another planet" in capsys.readouterr().err


def test_a_recording_of_another_size_brings_its_own_cells(tmp_path):
    big = Cfg(8, 64, 8, 8, 8, 4)

    class Sized(FakeBackend):
        def resume(self, d, **kw):
            r = super().resume(d, **kw)
            r.cfg = big
            return r

        def clean(self, a, n_cells):
            return {**a, "of": n_cells}, []

    async def story(t, live, b):
        d = tmp_path / "runs" / "my-big-world"
        d.mkdir(parents=True)
        FakeRecorder(d, 5, None, 20)
        await t.hear("frame", ok=lambda m: m["frame"] >= 1)
        await t.say(detail={"step": None, "cell": 300})
        assert "0 to 95" in (await t.hear("error"))["error"]
        await t.say(open="my-big-world")
        await t.hear("opened")
        await t.say(detail={"step": None, "cell": 300})
        assert (await t.hear("detail"))["detail"]["cell"] == 300
        await t.say(god={"type": "raise"}, at_step=13)
        assert (await t.hear("branch"))["run"] == "my-big-world-b"           # not "my-b"
        assert (await t.hear("god"))["god"]["of"] == big.n_cells
        await t.say(new={"seed": 3})
        await t.hear("new")
        assert live.cfg == b.cfg                                              # new planets keep the size asked for at the start
    visit(tmp_path, story, Sized())


def test_a_branch_that_breaks_leaves_nothing_behind(tmp_path):
    class Fragile(FakeBackend):
        def branch(self, *a, **kw):
            r = super().branch(*a, **kw)
            r.run_frames = lambda n: 1 / 0
            return r

    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 9)
        await t.say(god={"type": "raise"}, at_step=30)
        assert "ZeroDivision" in (await t.hear("error"))["error"]
        assert b.recs[1].closed and not (tmp_path / "runs" / "seed7-b").exists() and live.run_dir.name == "seed7"
        n = b.recs[0].n_frames
        await t.hear("frame", ok=lambda m: m["frame"] > n)
    visit(tmp_path, story, Fragile())


def test_a_broken_planet_can_be_taken_back(tmp_path):
    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 9)
        b.recs[0].run_frames = b.recs[0].flush = lambda *n: 1 / 0
        await t.hear("error")
        await t.say(god={"type": "raise"})
        assert "stopped" in (await t.hear("error"))["error"]
        await t.say(god={"type": "raise"}, at_step=30)
        assert (await t.hear("branch"))["branch"]["frame"] == 2
        await t.hear("frame", ok=lambda m: m["frame"] >= 5)
        assert live.error is None
    visit(tmp_path, story)


# --- with the real recorder and real god actions, on a make-believe world ------------------------------------------------

def test_with_real_history_and_god(tmp_path):
    history = pytest.importorskip("kindling.history")
    standin = pytest.importorskip("kindling.history.standin")
    cfg = Cfg(8, 256, 24, 16, 32, 4)
    kw = dict(step_fn=standin.step_fn(cfg))                         # apply_fn stays the default: kindling.god.apply

    class Real(Backend):
        def grow(self, seed, causes, d, **opts):
            return history.Recorder(standin.create(cfg, seed, 120), cfg, d, seed=seed, frames_per_chunk=4, **kw, **opts)

        def world_at(self, d, step):
            return history.replay(d, step, **kw)

    async def story(t, live, b):
        await t.hear("frame", ok=lambda m: m["frame"] >= 6, s=240)
        await t.say(pause=True)
        await t.hear("status", ok=lambda m: m["status"]["paused"], s=240)
        cell = int(np.asarray(live.rec.world.sites.cell)[0])
        await t.say(god={"type": "meteor", "cell": cell, "amount": 900}, at_step=30)
        m = await t.hear("branch", s=240)
        assert m["branch"]["frame"] == 2
        await t.say(god={"type": "nonsense"})
        assert "unknown action" in (await t.hear("error"))["error"]
        await t.say(detail={"step": None, "cell": cell, "radius_km": 60})
        d = (await t.hear("detail", s=240))["detail"]
        assert d["step"] == 39 and d["cells"]["cell"][0] == cell
        await t.say(detail={"step": 20, "cell": cell, "radius_km": 200})
        d = (await t.hear("detail", s=240))["detail"]
        assert d["step"] == 20 and d["sites"][0]["pop"] > 0 and len(d["people"]) == d["people_total"] and d["people"][0]["name"]
        ev = await (await t.client.get("/recording/events.json")).json()
        assert {"meteor", "god_act"} <= {e["kind"] for e in ev if e["step"] == 30}
    visit(tmp_path, story, Real(cfg, kw))
    assert history.verify(tmp_path / "runs" / "seed7-b", **kw) == 4   # the whole branch reruns bit for bit
