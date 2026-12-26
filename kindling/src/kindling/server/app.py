"""HTTP and websocket side.

    /                      the viewer                     /recording/<file>    the planet running now
    /runs/<run>/<file>     any recording in the folder    /live                websocket (also /recording/live)
    /api/state, /api/actions, /api/runs

A viewer sends one JSON object per message: {"god": action, "at_step": n|null}, {"speed": seasons per second, or null for
flat out}, {"pause": bool}, {"new": {"seed", "causes"}}, {"open": run name}, {"why": event id},
{"detail": {"step": n|null, "cell", "radius_km"}}, {"drafts": {"key", "n"}}. "re" may be added and comes back in the answer.

It receives {"frame": n} (a lower n than before means later frames are void), {"status": {...}}, {"new"|"branch"|"opened":
..., "run"}, {"god": action as understood, "at_step"}, {"why": {"id", ...}}, {"detail": ...}, {"drafts": [...]},
{"notice": text}, {"thinking": {"about": "why", "id", "share": 0..1, "text"}} while reruns are going on (never carries
"re") and {"error": text, "about": request}.
"""
import asyncio
import collections
import ipaddress
import json
import math
import mimetypes
import re
from pathlib import Path
from aiohttp import WSCloseCode, WSMsgType, web
from .live import Busy, Live

MAX_MESSAGE = 64 * 1024
MAX_CLIENTS = 64
FIRST_PLANET_S = 300.                    # how long a viewer that came early is kept waiting for the first planet
RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}")
FILE = re.compile(r"(?:(?:manifest|events|designs|cast|sites|peoples|why|actions)\.json|(?:land|chunk)_\d{5,9}\.bin)")
VIEWER = Path(__file__).resolve().parents[3] / "viewer"
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm",
         ".bin": "application/octet-stream", ".glsl": "text/plain", ".woff2": "font/woff2"}
LIVE, HUB, OPEN = (web.AppKey(n, object) for n in ("live", "hub", "open"))


class BadMessage(ValueError):
    pass


# --- viewers ------------------------------------------------------------------------------------------------------------

class Client:
    """One viewer. A slow one loses intermediate frame numbers, never the planet's time."""

    def __init__(self, ws):
        self.ws, self.out, self.more = ws, collections.deque(), asyncio.Event()
        self.tokens, self.t = 40., 0.
        self.top, self.loose = -1, False         # newest frame number told; may the last one waiting still be replaced?

    def put(self, msg):
        if msg.keys() == {"frame"}:
            on = msg["frame"] > self.top
            if on and self.loose and self.out:
                self.out.pop()               # a newer frame number replaces an unsent older one
            # going back is news in itself: it tells the viewer from where on history was rewritten
            self.top, self.loose = msg["frame"], on
        else:
            self.loose = False
        self.out.append(msg)
        if len(self.out) > 256:
            self.out.clear()
            asyncio.ensure_future(self.ws.close(code=WSCloseCode.TRY_AGAIN_LATER, message=b"too slow"))
        self.more.set()

    async def pump(self):
        while not self.ws.closed:
            await self.more.wait()
            self.more.clear()
            while self.out:
                try:
                    await self.ws.send_str(dumps(self.out.popleft()))
                except (ConnectionError, RuntimeError):      # gone without saying goodbye
                    return

    def allowed(self, now):
        """40 messages at once, 20 a second after that."""
        self.tokens, self.t = min(40., self.tokens + 20 * (now - self.t)), now
        self.tokens -= 1
        return self.tokens >= 0


class Hub:
    def __init__(self):
        self.clients, self.loop = set(), None

    def say(self, msg):
        """From any thread."""
        self._soon(self._all, msg)

    def to(self, client, re_=None):
        return lambda msg: self._soon(client.put, msg if re_ is None else {**msg, "re": re_})

    def _all(self, msg):
        for c in self.clients:
            c.put(msg)

    def _soon(self, fn, msg):
        try:
            self.loop.call_soon_threadsafe(fn, msg)
        except (RuntimeError, AttributeError):
            pass                         # the server is closing, or not open yet


def dumps(x):
    try:
        return json.dumps(x, separators=(",", ":"), allow_nan=False)
    except ValueError:
        return json.dumps(_finite(x), separators=(",", ":"))


def _finite(x):
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


# --- what a viewer may say -----------------------------------------------------------------------------------------------

def _no(x):
    raise BadMessage(f"{x} is not a number")


def _whole(name, v, lo, hi, none=False):
    if v is None and none:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) > 1e15 or v != int(v) or not lo <= v <= hi:
        raise BadMessage(f"'{name}' must be a whole number from {lo} to {hi}")
    return int(v)


def _object(name, v, keys):
    if not isinstance(v, dict):
        raise BadMessage(f"'{name}' must be an object")
    if odd := [str(k)[:30] for k in v if k not in keys]:
        raise BadMessage(f"'{name}' does not know {', '.join(odd[:5])}")
    return v


VERBS = ("god", "speed", "pause", "new", "open", "why", "detail", "drafts")


def parse(text, n_cells):
    """Untrusted text -> (request, arguments, tag to send back)."""
    try:
        m = json.loads(text, parse_constant=_no)
    except BadMessage:
        raise
    except (ValueError, RecursionError):
        raise BadMessage("that is not JSON") from None
    if not isinstance(m, dict):
        raise BadMessage("a message must be a JSON object")
    tag = m.pop("re", None)
    if not isinstance(tag, (str, int, type(None))) or len(str(tag)) > 64:
        raise BadMessage("'re' must be a short text or number")
    verbs = [k for k in m if k in VERBS]
    if len(verbs) != 1 or any(k not in VERBS and k != "at_step" for k in m) or ("at_step" in m and verbs != ["god"]):
        raise BadMessage(f"a message holds exactly one of: {', '.join(VERBS)}")
    k, v, big = verbs[0], m[verbs[0]], 2**31 - 1
    if k == "god":
        if not isinstance(v, dict):
            raise BadMessage("'god' must be an action object")
        return k, {"action": v, "at_step": _whole("at_step", m.get("at_step"), 0, big, True)}, tag
    if k == "speed":
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1e9):
            raise BadMessage("'speed' must be a number of seasons per second above 0, or null for flat out")
        return k, {"x": v}, tag
    if k == "pause":
        if not isinstance(v, bool):
            raise BadMessage("'pause' must be true or false")
        return k, {"on": v}, tag
    if k == "new":
        v = _object(k, v, ("seed", "causes"))
        if not isinstance(v.get("causes") or {}, dict):
            raise BadMessage("'causes' must be an object such as {\"tilt\": 40}")
        return k, {"seed": _whole("seed", v.get("seed"), 0, big), "causes": v.get("causes") or {}}, tag
    if k == "open":
        if not isinstance(v, str) or not RUN.fullmatch(v):
            raise BadMessage("'open' must be the name of a recording")
        return k, {"name": v}, tag
    if k == "why":
        return k, {"event": _whole(k, v, 0, big)}, tag
    if k == "drafts":
        v = _object(k, v, ("key", "n"))
        return k, {"key": _whole("key", v.get("key", 0), 0, big), "n": _whole("n", v.get("n", 12), 1, 24)}, tag
    v = _object(k, v, ("step", "cell", "radius_km"))
    r = v.get("radius_km", 10)
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 <= r <= 200:
        raise BadMessage("'radius_km' must be 0 to 200")
    return k, {"step": _whole("step", v.get("step"), 0, big, True), "cell": _whole("cell", v.get("cell"), 0, n_cells - 1),
               "radius_km": float(r)}, tag


async def socket(request):
    hub, live = request.app[HUB], request.app[LIVE]
    if len(hub.clients) >= MAX_CLIENTS:
        raise web.HTTPServiceUnavailable(text="too many viewers")
    ws = web.WebSocketResponse(max_msg_size=MAX_MESSAGE, heartbeat=30)
    await ws.prepare(request)
    c = Client(ws)
    c.put({"status": live.state()})
    if live.frames:
        c.put({"frame": live.frames - 1})
    hub.clients.add(c)
    pump = asyncio.ensure_future(c.pump())
    clock = asyncio.get_running_loop().time
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                if msg.type == WSMsgType.BINARY:
                    c.put({"error": "messages must be text"})
                continue
            tag = None
            try:
                if not c.allowed(clock()):
                    raise BadMessage("too many messages at once; slow down")
                what, kw, tag = parse(msg.data, live.cfg.n_cells)
                live.ask(what, hub.to(c, tag), **kw)
            except (BadMessage, Busy) as e:
                hub.to(c, tag)({"error": str(e)})
    finally:
        hub.clients.discard(c)
        pump.cancel()
    return ws


# --- files --------------------------------------------------------------------------------------------------------------

class PlainFile(web.FileResponse):
    """A file exactly as it lies on disk: gzipped chunks must not be announced as an encoding, or browsers would undo it."""

    def __init__(self, path):
        kind = TYPES.get(path.suffix) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if kind.startswith("text/") or kind == "application/json":
            kind += "; charset=utf-8"
        super().__init__(path, headers={"Content-Type": kind, "Cache-Control": "no-cache"})


async def recorded(folder, name, live=False):
    if not FILE.fullmatch(name):
        raise web.HTTPNotFound(text="a recording has no such file")
    path = folder / name
    if name == "manifest.json" and live:
        # tells the viewer to open the websocket; everything else about the file stays as it is
        try:
            raw = await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError:
            raise web.HTTPNotFound() from None
        return web.Response(body=b'{"live":true,' + raw.lstrip()[1:], content_type="application/json", charset="utf-8",
                            headers={"Cache-Control": "no-store"})
    if not path.is_file():
        raise web.HTTPNotFound(text="not there (yet)")
    return PlainFile(path)


async def current(request):
    live, t = request.app[LIVE], 0.
    while live.run_dir is None and live.error is None and t < request.app[OPEN]["patience"]:
        await asyncio.sleep(.1)
        t += .1
    if live.run_dir is None:
        raise web.HTTPServiceUnavailable(text=live.error or "the planet is still being made", headers={"Retry-After": "5"})
    return await recorded(live.run_dir, request.match_info["name"], live=True)


async def archived(request):
    run = request.match_info["run"]
    if not RUN.fullmatch(run):
        raise web.HTTPNotFound(text="there is no such recording")
    return await recorded(request.app[LIVE].runs / run, request.match_info["name"])


async def viewer(request):
    root = request.app[OPEN]["viewer"]
    parts = (request.match_info["path"] or "index.html").split("/")
    if any(p in ("", ".", "..") or p.startswith(".") or "\\" in p or "\0" in p for p in parts):
        raise web.HTTPNotFound()
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise web.HTTPNotFound()
    return PlainFile(path)


async def state(request):
    return web.json_response(request.app[LIVE].state(), dumps=dumps)


async def actions(request):
    return web.json_response(await asyncio.to_thread(request.app[LIVE].backend.catalogue), dumps=dumps)


async def runs(request):
    live = request.app[LIVE]

    def look():
        out = []
        for d in sorted(live.runs.iterdir()) if live.runs.is_dir() else []:
            m = live.backend.json(d / "manifest.json") if RUN.fullmatch(d.name) and d.is_dir() else None
            if m:
                out.append({"run": d.name, "title": m.get("title"), "seed": m.get("seed"), "n_frames": m.get("n_frames"),
                            "text": m.get("planet_text"), "branch": m.get("branch"), "now": d == live.run_dir})
        return out
    return web.json_response(await asyncio.to_thread(look), dumps=dumps)


# --- who may ask ---------------------------------------------------------------------------------------------------------

def host_name(value):
    """'[::1]:80' -> '::1', 'localhost:80' -> 'localhost'"""
    value = (value or "").strip().lower()
    return value[1:value.find("]")] if value.startswith("[") else value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def is_known_host(name, extra):
    """Names a browser may use for this server. Anything else is a web page that pointed its own name at us."""
    if name in extra or name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback or bool(extra)      # on the network an address cannot be faked this way
    except ValueError:
        return False


@web.middleware
async def guard(request, handler):
    if not is_known_host(host_name(request.headers.get("Host")), request.app[OPEN]["hosts"]):
        raise web.HTTPForbidden(text="unknown host name")
    origin = request.headers.get("Origin")
    if origin is not None and request.path.endswith("/live") and origin.split("://")[-1].lower() != request.headers["Host"].lower():
        raise web.HTTPForbidden(text="another web page may not steer this planet")
    r = await handler(request)
    if not r.prepared:
        r.headers.setdefault("X-Content-Type-Options", "nosniff")
    return r


def make_app(live: Live, *, viewer_dir=VIEWER, hosts=(), patience=FIRST_PLANET_S, first=None):
    """first: (what, arguments) to begin with, given to live.start when the server opens."""
    app = web.Application(middlewares=[guard], client_max_size=1024)
    hub = Hub()
    live.say = hub.say
    app[LIVE], app[HUB] = live, hub
    app[OPEN] = {"viewer": Path(viewer_dir).resolve(), "hosts": frozenset(h.lower() for h in hosts), "patience": patience}
    app.add_routes([web.get("/live", socket), web.get("/recording/live", socket), web.get("/recording/{name}", current),
                    web.get("/runs/{run}/{name}", archived), web.get("/api/state", state), web.get("/api/actions", actions),
                    web.get("/api/runs", runs), web.get("/{path:.*}", viewer)])

    async def begin(app):
        hub.loop = asyncio.get_running_loop()
        if first:
            live.start(first[0], **first[1])

    async def leave(app):
        for c in list(hub.clients):
            await c.ws.close(code=WSCloseCode.GOING_AWAY, message=b"server closed")

    async def end(app):
        if not await asyncio.to_thread(live.stop):
            print("server: the planet did not stop in time; the recording ends at its last published frame")
    app.on_startup.append(begin)
    app.on_shutdown.append(leave)
    app.on_cleanup.append(end)
    return app
