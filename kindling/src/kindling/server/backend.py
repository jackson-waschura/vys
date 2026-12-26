"""Everything the server needs from the simulation, in one replaceable object. All imports of other packages happen here
and only when used, so the server can be tested with a fake and starts to answer before JAX has loaded."""
import inspect
import json
import math
from pathlib import Path


class Backend:
    refusal = (ValueError,)          # what a bad request raises; its text is shown to the person

    def __init__(self, cfg, recorder_options=None):
        self.cfg, self.options, self._json = cfg, recorder_options or {}, {}

    def is_bad_action(self, e):
        from kindling.god import BadAction
        return isinstance(e, BadAction)

    # --- making and continuing recordings: each returns a history.Recorder --------------------------------------------
    def grow(self, seed, causes, run_dir, **opts):
        import kindling.world as world
        from kindling import history, planet
        over = self.causes(causes)
        grown = planet.causes_from_seed(seed, **over)
        w = _by_name(world.create, cfg=self.cfg, seed=seed, causes=grown if over else None)
        try:
            text = planet.describe(grown)
        except Exception as e:                                          # words are not worth losing a planet over
            print(f"server: no planet text ({type(e).__name__}: {e})")
            text = ""
        return history.Recorder(w, self.cfg, run_dir, seed=seed, planet_text=text, **{**self.options, **opts})

    def resume(self, run_dir, **opts):
        from kindling import history
        return history.resume(run_dir, **{**self.options, **opts})

    def branch(self, run_dir, step, action, new_dir, **opts):
        from kindling import history
        return history.branch(run_dir, step, action, new_dir, **{**self.options, **opts})

    # --- requests -------------------------------------------------------------------------------------------------------
    def causes(self, given):
        from kindling.planet.causes import LIMITS
        if not isinstance(given or {}, dict):
            raise ValueError("'causes' must be an object such as {\"tilt\": 40}")
        out = {}
        for k, v in (given or {}).items():
            if k not in LIMITS:
                raise ValueError(f"unknown cause {str(k)[:40]!r}; a planet has {', '.join(LIMITS)}")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or abs(v) > 1e9 or not math.isfinite(v):
                raise ValueError(f"cause '{k}' must be a number")
            out[k] = min(max(float(v), LIMITS[k][0]), LIMITS[k][1])
        return out

    def clean(self, action, n_cells):
        """(complete action, names of keys that were ignored)"""
        from kindling import god
        ignored = []
        return god.clean(action, n_cells, ignored), ignored

    def catalogue(self):
        from kindling import god
        from kindling.planet.causes import LIMITS
        return {"actions": god.catalogue(), "causes": {k: list(v) for k, v in LIMITS.items()}}

    def drafts(self, key, n):
        """n rough planets to choose from, best first."""
        import jax
        from kindling import planet
        from kindling.core.config import TIERS
        d = planet.drafts(jax.random.PRNGKey(key), n, TIERS["test"])
        c = d["causes"]
        return [{"seed": int(d["seed"][i]), "text": d["text"][i], "n_face": TIERS["test"].n_face,
                 "causes": {k: _short(getattr(c, k)[i]) for k in c.__dataclass_fields__ if k != "seed"},
                 "height": [int(x) for x in d["height"][i]]} for i in range(len(d["seed"]))]

    def why(self, run_dir, event_id, progress=None):
        """Counterfactual answer for one event. progress(share, text) is called now and then."""
        done = self.json(Path(run_dir) / "why.json") or {}
        if str(event_id) in done:
            return done[str(event_id)]
        event = next((e for e in self.json(Path(run_dir) / "events.json") or [] if e["id"] == event_id), None)
        if event is None:
            raise ValueError(f"there is no event {event_id}")
        try:
            from kindling.watcher import why
        except ImportError:                                             # FALLBACK until `watcher` is there
            return {"text": "Only recorded causes are known; nothing was rerun.", "chain": event.get("causes", []), "trials": 0}
        from kindling import history
        return _by_name(why, event=event, event_id=event_id, run_dir=run_dir, run=run_dir, path=run_dir, progress=progress,
                        rec=history.Recording(run_dir), recording=history.Recording(run_dir))

    def world_at(self, run_dir, step):
        from kindling import history
        return history.replay(run_dir, step)

    def warm(self, cfg):
        """Compile what the first god action needs, while nobody is waiting for it."""
        from kindling import god
        god.prepare(cfg)

    def detail(self, w, run_dir, cell, radius_km):
        from .detail import detail
        d = Path(run_dir)
        return detail(w, cell, radius_km, designs=self.json(d / "designs.json"), cast=self.json(d / "cast.json"),
                      sites=self.json(d / "sites.json"))

    def json(self, path):
        """A side file, read again only when it has changed."""
        try:
            s = path.stat()
            stamp = (s.st_mtime_ns, s.st_size, s.st_ino)
            known = self._json.get(path)                # several threads read here; hold on to what was found
            if known is None or known[0] != stamp:
                if len(self._json) > 12:
                    self._json.clear()
                known = self._json[path] = (stamp, json.loads(path.read_bytes()))
            return known[1]
        except FileNotFoundError:
            return None


def _by_name(fn, **have):
    """Call fn with whichever of our values its parameter names ask for."""
    ps = inspect.signature(fn).parameters.values()
    if any(p.kind == p.VAR_POSITIONAL for p in ps):
        raise TypeError(f"{fn} does not name its parameters")
    kw = {p.name: have[p.name] for p in ps if p.name in have and p.kind != p.VAR_KEYWORD}
    kw = {k: v for k, v in kw.items() if v is not None or inspect.signature(fn).parameters[k].default is inspect.Parameter.empty}
    missing = [p.name for p in ps if p.default is p.empty and p.name not in kw and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]
    if missing:
        raise TypeError(f"{fn.__module__}.{fn.__name__} wants {missing}, which the server does not have")
    return fn(**kw)


def _short(x):
    return float(f"{float(x):.4g}")
