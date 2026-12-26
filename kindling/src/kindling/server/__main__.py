"""python -m kindling.server --seed 7 --tier laptop"""
import argparse
import os
import socket
from pathlib import Path
from aiohttp import web
from .app import RUN, VIEWER, make_app
from .backend import Backend
from .live import Live

HOME = Path(__file__).resolve().parents[3]


def addresses():
    """This machine's names and addresses on the local network."""
    name, out = socket.gethostname(), set()
    try:
        out |= {x[4][0] for x in socket.getaddrinfo(name, None, socket.AF_INET)}
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))          # sends nothing; asks which address the network card has
            out.add(s.getsockname()[0])
        except OSError:
            pass
    return name, sorted(a for a in out if not a.startswith("127."))


def cause(text):
    k, _, v = text.partition("=")
    try:
        return k, float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"write it as name=number, not {text!r}") from None


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m kindling.server", description="Grow a planet and watch it live in the browser.")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tier", default="laptop", choices=["test", "small", "laptop", "desktop", "full"])
    p.add_argument("--cause", type=cause, action="append", default=[], metavar="NAME=NUMBER", help="fix one of the planet's causes, e.g. tilt=50; may be repeated")
    p.add_argument("--resume", metavar="RUN", help="open a recording from the runs folder instead of growing a new planet")
    p.add_argument("--speed", default="4", help="seasons per second, or 'max' (default 4: a year a second)")
    p.add_argument("--years", type=float, help="pause after this many years, for overnight runs")
    p.add_argument("--runs", type=Path, default=HOME / "runs", help="folder for recordings")
    p.add_argument("--viewer", type=Path, default=VIEWER)
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--lan", action="store_true", help="let other devices on your network watch and meddle; there is no password")
    a = p.parse_args(argv)
    if not 0 <= a.seed < 2**31:
        p.error("--seed must be 0 to 2147483647")
    try:
        speed = None if a.speed == "max" else float(a.speed)
        assert speed is None or speed > 0
    except (ValueError, AssertionError):
        p.error("--speed must be a number above 0, or 'max'")
    # a second start finds everything compiled
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(HOME / ".jax_cache"))
    from kindling.core.config import TIERS, STEPS_PER_YEAR, Cfg
    cfg, first = TIERS[a.tier], ("new", {"seed": a.seed, "causes": dict(a.cause)})
    if a.resume:
        run = a.runs / a.resume / "run.json"
        if not RUN.fullmatch(a.resume) or not run.is_file():
            p.error(f"there is no recording {a.resume!r} in {a.runs}")
        import json
        cfg, first = Cfg(**json.loads(run.read_text())["cfg"]), ("open", {"name": a.resume})
    where = "0.0.0.0" if a.lan else "127.0.0.1"
    with socket.socket() as probe:                   # before anything is grown
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((where, a.port))
        except (OSError, OverflowError) as e:
            p.error(f"port {a.port} cannot be used ({e}); is another planet running? Choose one with --port")
    live = Live(Backend(cfg), a.runs, speed=speed, until_frames=round(a.years * STEPS_PER_YEAR / 13) if a.years else None)
    hosts = ()
    if a.lan:
        name, nets = addresses()
        hosts = (name, f"{name}.local", *nets)
        print("Anyone on your network can watch and change this planet:")
        for h in nets or [name]:
            print(f"  http://{h}:{a.port}/")
    print(f"Open http://localhost:{a.port}/   (Ctrl+C ends; recordings are kept in {a.runs})", flush=True)
    web.run_app(make_app(live, viewer_dir=a.viewer, hosts=hosts, first=first), host=where,
                port=a.port, print=None)


if __name__ == "__main__":
    main()
