"""The viewer, the live planet and god actions over HTTP: `python -m kindling.server --seed 7 --tier laptop`.

    make_app(live, ...) -> aiohttp Application     messages and addresses are described in app.py
    Live(backend, runs_dir, ...)                   the planet's thread
    Backend(cfg)                                   everything taken from the simulation; tests replace it
"""
from .app import make_app
from .backend import Backend
from .live import Live

__all__ = ["make_app", "Backend", "Live"]
