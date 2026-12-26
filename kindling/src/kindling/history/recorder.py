"""Record a running world; rerun it exactly; branch it.

    rec = Recorder(world, cfg, "runs/x", seed=7)      # frame 0 is the world as given
    rec.run(52 * 300)                                 # weeks
    rec.act({"type": "quake", "cell": 91, ...})       # now; logged, so replays repeat it
    rec.close()
    w = replay("runs/x", step=2600)                   # bit-identical, checked against a fingerprint per frame
    alt = branch("runs/x", 2600, {"type": "meteor", ...}, "runs/x-meteor"); alt.run(52 * 50); alt.close()

The simulation thread only launches device work and hands the results on. One thread turns them into files, a second
writes checkpoints. If the disk falls far behind, the simulation waits rather than filling memory; `Recorder.stalled`
says for how long.
"""
import functools
import dataclasses
import hashlib
import inspect
import json
import os
import queue
import shutil
import threading
import time
import traceback
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K
from ..core import names as I
from . import names, store
from .book import Book
from .observe import FIELDS, PERSON_FIELDS, SEASON, SITE_FIELDS, _river, engine, new_eye, own


class ReplayDiverged(RuntimeError):
    pass


# --- how the world moves --------------------------------------------------------------------------------------------

def _call_by_name(fn, **have):
    """Call fn with whichever of our values its parameter names ask for."""
    alias = {"w": "w", "world": "w", "cfg": "cfg", "g": "g", "grid": "g", "key": "key", "action": "action"}
    ps = inspect.signature(fn).parameters.values()
    return fn(*[have[alias[p.name]] for p in ps if p.name in alias and p.default is p.empty and p.kind != p.KEYWORD_ONLY])


@functools.lru_cache(maxsize=8)
def default_step(cfg):
    """kindling.world.step as w -> w."""
    from .. import world
    from ..core.grid import make_grid
    g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))
    return lambda w: _call_by_name(world.step, w=w, cfg=cfg, g=g, key=jax.random.fold_in(w.key, w.step))


@functools.lru_cache(maxsize=8)
def default_apply(cfg):
    """kindling.god.apply as (w, action) -> w."""
    from ..core.grid import make_grid
    g = jax.tree.map(jnp.asarray, make_grid(cfg.n_face))

    def f(w, action):
        from .. import god
        return _call_by_name(god.apply, w=w, cfg=cfg, g=g, action=action)
    return f


def _plain(action):
    """The action exactly as it will be read back from the log, so that the live run and every replay get the same one."""
    if not isinstance(action, dict):
        raise ValueError("an action is a dict such as {'type': 'quake', 'cell': 91}")
    return json.loads(store.dumps(action))


def _act(w, action, apply_fn):
    """Events are cleared first so that only the action's own are left to record; `world.step` clears them anyway."""
    w = w.replace(ev=w.ev.replace(kind=w.ev.kind * 0, n=jnp.int32(0)))
    return own(apply_fn(w, action))


@functools.lru_cache(maxsize=1)
def _source():
    """Short hash of the simulation's code and learned weights: tells why an old recording no longer replays. Taken once
    per process, because that is how often the code is loaded."""
    root, h = Path(__file__).parents[1], hashlib.sha256()
    for d in ("core", "economy", "god", "invent", "lead", "materials", "nature", "people", "planet", "workshop", "world"):
        for f in sorted((root / d).rglob("*")):
            if f.suffix in (".py", ".npz"):
                h.update(f.relative_to(root).as_posix().encode() + f.read_bytes())
    return h.hexdigest()[:16]


def _maker(step, builtin):
    """What makes the frames from this step on. builtin: kindling.world.step and not a function we were given."""
    return {"step": step, "source": _source() if builtin else None, "jax": jax.__version__, "platform": jax.default_backend(),
            "device": str(jax.devices()[0].device_kind)}


def _changes(a, b):
    return [f"{k} was {a.get(k)}, is {b.get(k)}" for k in ("source", "jax", "platform", "device") if a.get(k) != b.get(k)]


def _describers(cfg):
    """Words from other packages where they exist; `Book` has plain ones of its own."""
    out = {}
    try:
        from ..god import clean, describe
        out["describe_action"] = lambda a: describe(clean(a, cfg.n_cells))
    except ImportError:
        pass
    for name, mod, fn in (("describe", "watcher", "describe_event"), ("describe_design", "workshop", "describe"),
                          ("describe_material", "materials", "describe_material")):
        try:
            out[name] = getattr(__import__(f"kindling.{mod}", fromlist=[fn]), fn)
        except (ImportError, AttributeError):
            pass
    try:
        from ..watcher import Teller
        out["teller"] = Teller()
    except ImportError:
        pass
    return out


def _drainage(w, area):
    """m3/s from the shape of the land alone (300 mm of runoff a year), for worlds whose rivers have not run yet."""
    down, C = np.asarray(w.land.down), len(area)
    flow = np.asarray(area, np.float64) * 1e6 * .3 / 31557600.
    flow[np.asarray(w.land.height) < 0] = 0
    down = np.where((down < 0) | (down >= C), np.arange(C), down)
    waits = np.bincount(down[down != np.arange(C)], minlength=C)
    ready = np.nonzero(waits == 0)[0]
    while len(ready):
        ready = ready[down[ready] != ready]
        np.add.at(flow, down[ready], flow[ready])
        np.subtract.at(waits, down[ready], 1)
        to = np.unique(down[ready])
        ready = to[waits[to] == 0]
    return jnp.asarray(flow, jnp.float32)


# --- the recorder ---------------------------------------------------------------------------------------------------

class Recorder:
    """See the module text. on_frame(n_frames) is called from the writer thread after each publication, which
    happens every publish_s seconds at most (0: after every frame)."""

    def __init__(self, world, cfg, out_dir, *, step_fn=None, apply_fn=None, seed=None, title=None, planet_text="",
                 frames_per_chunk=16, ckpt_every=10, ckpt_keep=96, ckpt_gb=8., publish_s=2.0, level=6, on_frame=None,
                 max_events_per_frame=24, describe=True, _from=None):
        self.cfg, self.dir = cfg, Path(out_dir)
        self.step_fn, self.apply_fn = step_fn or default_step(cfg), apply_fn or default_apply(cfg)
        self.engine = engine(self.step_fn, cfg)
        self.ckpt_every, self.ckpt_keep, self.publish_s, self.on_frame = ckpt_every, ckpt_keep, publish_s, on_frame
        self.ckpt_bytes, self.builtin = ckpt_gb * 1e9, step_fn is None
        self.stalled = 0.
        self._error, self._deaf = None, False
        self._next_publish, self._t0 = 0., time.time()
        (self.dir / "ckpt").mkdir(parents=True, exist_ok=True)
        if _from is None:
            if (self.dir / "manifest.json").exists():
                raise FileExistsError(f"{self.dir} already holds a recording; use resume() or another directory")
            self._begin(world, seed, title, planet_text, frames_per_chunk, level, max_events_per_frame, describe)
        else:
            self._continue(level, max_events_per_frame, describe, **_from)
        self._q, self._cq = queue.Queue(8), queue.Queue(2)
        self._writer = threading.Thread(target=self._work, args=(self._q, self._write), daemon=True, name="recorder")
        self._saver = threading.Thread(target=self._work, args=(self._cq, self._save), daemon=True, name="checkpoints")
        self._writer.start()
        self._saver.start()
        if _from is None:
            self.world, self._eye, notes = self._look(self.world, self._eye)
            self._put(self._q, ("notes", notes, 1, False))
            self._frame()
        else:
            self._put(self._q, ("publish",))

    def _begin(self, world, seed, title, planet_text, per, level, cap, describe):
        w, cfg = own(world), self.cfg
        self.step = self.step0 = int(w.step)
        eye = new_eye(w, cfg)
        known = float(jnp.max(w.water.flow)) > 0
        river = _river(w.water.flow if known else _drainage(w, np.asarray(self.engine.area)), w.land.height)
        self.world, self._eye = w, own(eye.replace(river_ref=river))
        self.actions, self.applied = [], 0
        seed = int(w.causes.seed) if seed is None else int(seed)
        self.seed = seed
        self.book = Book(seed, cfg, cap, **(_describers(cfg) if describe else {}))
        self.chunks = store.ChunkWriter(self.dir, per, level)
        self.digests, self.n_frames, self.frames = [], 0, 0      # published, and launched
        self.manifest = {
            "version": 1, "title": title or names.planet(seed), "seed": seed,
            "causes": {f.name: _num(getattr(w.causes, f.name)) for f in dataclasses.fields(w.causes)},
            "planet_text": planet_text, "n_face": cfg.n_face, "radius_km": K.RADIUS_KM, "step0": self.step0,
            "steps_per_frame": SEASON, "n_frames": 0, "frames_per_chunk": per, "chunks": [], "land": [],
            "fields": [{"name": n, "lo": lo, "hi": hi, "log": log} for n, lo, hi, log in FIELDS],
            "site_fields": SITE_FIELDS, "person_fields": PERSON_FIELDS,
            "names": {"jobs": I.JOBS, "plan": I.PLAN, "events": I.EVENTS, "parts": I.PARTS, "orients": I.ORIENTS,
                      "effects": I.EFFECTS, "temper": I.TEMPERS, "props": I.PROPS, "processes": I.PROCESSES},
            "mats": [], "summary": {k: [] for k in ("pop", "sites", "machines", "power", "designs", "dropped", "bad")},
            "events": "events.json", "designs": "designs.json", "cast": "cast.json", "sites": "sites.json",
            "peoples": "peoples.json", "why": "why.json", "bad_numbers": 0, "events_dropped": 0, "branch": None}
        try:
            from ..god import KINDS
            self.manifest["names"]["acts"] = KINDS          # a god_act event carries an index into it as `a`
        except ImportError:
            pass
        store.write_atomic(self.dir / "run.json", store.dumps({"cfg": dataclasses.asdict(cfg), "made_by": [_maker(self.step, self.builtin)]}))
        store.write_atomic(self.dir / "actions.json", b"[]")
        store.write_atomic(self.dir / "why.json", b"{}")

    def _continue(self, level, cap, describe, w, eye, frame, applied, actions, manifest):
        """Pick up at a recorded frame. The directory already holds everything up to it."""
        self.world, self._eye, self.actions, self.applied = own(w), own(eye), actions, applied
        m = self.manifest = manifest
        self.seed, self.step0 = m["seed"], m["step0"]
        self.step = self.step0 + frame * SEASON
        self.n_frames = self.frames = frame + 1
        per = m["frames_per_chunk"]
        whole, rest = divmod(frame + 1, per)
        self.chunks = store.ChunkWriter(self.dir, per, level)
        self.chunks.done = m["chunks"][:whole]
        self.chunks.bytes = sum((self.dir / p).stat().st_size for p in self.chunks.done)
        args = (6 * m["n_face"] ** 2, len(m["fields"]), len(m["site_fields"]), len(m["person_fields"]))
        tail = store.read_chunk(self.dir / m["chunks"][frame // per], frame % per + 1, *args)
        if rest:
            for f in tail:
                self.chunks.add(*f)
        self.digests = np.fromfile(self.dir / "digests.u32", "<u4")[:frame + 1].tolist()
        m["summary"] = {k: v[:frame + 1] for k, v in m["summary"].items()}
        m["land"] = [x for x in m["land"] if x["frame"] <= frame]
        self.book = Book(self.seed, self.cfg, cap, **(_describers(self.cfg) if describe else {}))
        self.book.load(self.dir, self.step, tail[-1][1], frame, m["mats"], tail[-1][2])
        if self.book.teller:
            self._remind(frame, args)
        had = lambda k, whole: m["summary"][k][-1] if m["summary"].get(k) else m.get(whole, 0)
        self.book.dropped, m["bad_numbers"] = had("dropped", "events_dropped"), had("bad", "bad_numbers")
        run = store.read_json(self.dir / "run.json")
        now, last = _maker(self.step, self.builtin), run.get("made_by", [{}])[-1]
        if run.get("made_by") and _changes(last, now):
            print(f"history: {self.dir} goes on from step {self.step} under other conditions: {'; '.join(_changes(last, now))}")
            run["made_by"].append(now)
            store.write_atomic(self.dir / "run.json", store.dumps(run))
        store.write_atomic(self.dir / "actions.json", store.dumps(self.actions))

    def _remind(self, frame, args):
        """Show the teller the last years again: it finds stories by comparing seasons."""
        m, per = self.manifest, self.manifest["frames_per_chunk"]
        first, teller = max(0, frame + 1 - self.book.teller.LOOK), self.book.teller
        for c in range(first // per, frame // per + 1):
            for k, x in enumerate(store.read_chunk(self.dir / m["chunks"][c], min(per, frame + 1 - c * per), *args)):
                if c * per + k >= first:
                    teller.remember(c * per + k, self.step0 + (c * per + k) * SEASON, x[1])

    # --- simulation side ------------------------------------------------------------------------------------------------
    def run(self, steps):
        """Advance by this many weeks, applying scheduled actions on the way."""
        end = self.step + int(steps)
        while self.step < end:
            self._due()
            stop = self.step0 + ((self.step - self.step0) // SEASON + 1) * SEASON
            n = min(end, stop, *[a["step"] for a in self.actions[self.applied:self.applied + 1]]) - self.step
            self.world, self._eye, notes = self.engine.advance(self.world, self._eye, n)
            self.step += n
            self._put(self._q, ("notes", notes, n, False))
            if self.step == stop:
                self._frame()

    def run_frames(self, n):
        """Advance to the n-th next frame boundary."""
        for _ in range(n):
            self.run(SEASON - (self.step - self.step0) % SEASON)

    def act(self, action):
        """Apply a god action to the world as it stands now."""
        self.schedule(self.step, action)
        self._due()

    def schedule(self, step, action):
        """Apply an action when the run reaches `step`, after the frame of that step is taken."""
        step, action = int(step), _plain(action)
        if step < self.step:
            raise ValueError(f"step {step} is past; use branch() to change history")
        i = len(self.actions)
        while i > self.applied and self.actions[i - 1]["step"] > step:
            i -= 1
        self.actions.insert(i, {"step": step, "action": action})
        store.write_atomic(self.dir / "actions.json", store.dumps(self.actions))

    def _due(self):
        refused = None
        while self.applied < len(self.actions) and self.actions[self.applied]["step"] == self.step:
            a = self.actions[self.applied]["action"]
            try:
                w = _act(self.world, json.loads(json.dumps(a)), self.apply_fn)
            except Exception as e:
                # An action the world refuses must not stay in the log, or no replay could get past it. Others due in
                # the same week still happen.
                self.actions.pop(self.applied)
                store.write_atomic(self.dir / "actions.json", store.dumps(self.actions))
                refused = refused or e
                continue
            self.applied += 1
            self.world, self._eye, notes = self._look(w, self._eye)
            self._put(self._q, ("notes", notes, 1, a))
        if refused:
            raise refused

    def _look(self, w, eye):
        eye, o = self.engine.look(w, eye)
        return w, eye, jax.tree.map(lambda x: x[None], o)

    def _frame(self):
        self._eye, out = self.engine.snap(self.world, self._eye)
        f, self.frames = self.frames, self.frames + 1
        self._put(self._q, ("frame", out, f))
        if f % self.ckpt_every == 0:
            self.checkpoint()

    def checkpoint(self):
        """Save the world as it stands. Happens by itself every `ckpt_every` frames."""
        self._put(self._cq, (own((self.world, self._eye)), self.step, self.applied))

    def _put(self, q, item):
        if self._error:
            raise RuntimeError("the recording thread failed; the recording ends at the last published frame") from self._error
        try:
            q.put_nowait(item)
        except queue.Full:
            jax.block_until_ready(item[1:])      # until then it is the simulation that is late, not the disk
            t = time.perf_counter()
            q.put(item)
            self.stalled += time.perf_counter() - t

    def flush(self):
        """Wait until everything launched so far is on disk and visible to readers."""
        self._put(self._q, ("publish",))
        self._q.join()
        self._cq.join()
        if self._error:
            raise RuntimeError("the recording thread failed") from self._error

    def close(self, checkpoint=True):
        """Finish the files. A part-finished season is left out of them; resume() runs it again."""
        if not self._writer.is_alive():
            return
        try:
            if checkpoint and (self.step - self.step0) % SEASON == 0:
                self.checkpoint()
            self.flush()
        finally:
            self._stop()

    def _stop(self):
        self._q.put(None)
        self._cq.put(None)
        self._writer.join()
        self._saver.join()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        if kind is None:
            self.close()
        else:
            try:
                self.close(checkpoint=False)
            except RuntimeError:
                pass

    # --- writer threads -------------------------------------------------------------------------------------------------
    def _work(self, q, fn):
        while (item := q.get()) is not None:
            try:
                if self._error is None:
                    fn(*item)
            except BaseException as e:
                self._error = e
            finally:
                q.task_done()

    def _save(self, tree, step, applied):
        # Named by step; `applied` tells how many god actions went before. The first one taken at a step is never replaced
        # by one after that step's actions: from the earlier one both can be reached.
        path = self.dir / "ckpt" / f"{step:09d}.npz"
        if not path.exists():
            store.save_tree(path, tree, step=step, applied=applied)
            store.thin(self.dir, self.ckpt_keep, self.ckpt_bytes)

    def _write(self, what, *a):
        if what == "notes":
            o, n, acted = a
            self.book.notes(jax.device_get(o), n, acted)
        elif what == "frame":
            self._write_frame(*a)
            if time.monotonic() >= self._next_publish:
                self._publish()
        else:
            self._publish()

    def _write_frame(self, x, f):
        heavy = {k: x.pop(k) for k in ("height", "plate", "river")}
        x = jax.device_get(x)
        # fewer columns when an older recording goes on: its rows keep the width they began with
        rows, cast = x["sites"][:int(x["n_sites"]), :len(self.manifest["site_fields"])], x["cast"][:int(x["n_cast"])]
        self.chunks.add(x["fields"], rows, cast)
        m = self.manifest
        if f == 0 or x["land"]:
            path = f"land_{f:05d}.bin"
            store.write_atomic(self.dir / path, store.pack_land(**heavy))
            m["land"].append({"frame": f, "path": path})
        for k, v in x["sum"].items():
            m["summary"][k].append(_num(v))
        m["bad_numbers"] += int(x["bad"])
        self.digests.append(int(x["digest"]))
        self.book.frame(f, self.step0, x, rows, cast)
        m["summary"].setdefault("dropped", [0] * f).append(self.book.dropped)       # both counted from the start
        m["summary"].setdefault("bad", [0] * f).append(m["bad_numbers"])
        self.n_frames = f + 1

    def _publish(self):
        """Data first, manifest last: whatever the manifest mentions is already there."""
        t = time.monotonic()
        self.chunks.flush()
        self.book.write(self.dir)
        store.write_atomic(self.dir / "digests.u32", np.asarray(self.digests, "<u4").tobytes())
        self.manifest.update(n_frames=self.n_frames, chunks=self.chunks.done, mats=self.book.mats,
                             events_dropped=self.book.dropped)
        store.write_atomic(self.dir / "manifest.json", store.dumps(self.manifest))
        now = time.monotonic()
        # long histories take longer to write out; never spend more than a tenth of the time on it
        self._next_publish = now + (max(self.publish_s, 10 * (now - t)) if self.publish_s else 0)
        if self.on_frame:
            try:
                self.on_frame(self.n_frames)
            except Exception:          # whoever listens must not be able to end the recording
                if not self._deaf:
                    traceback.print_exc()
                self._deaf = True


def _num(x):
    x = np.asarray(x).item()
    return x if isinstance(x, int) else float(f"{x:.6g}") if np.isfinite(x) else 0.


# --- going back -----------------------------------------------------------------------------------------------------

def _setup(run_dir, step_fn, apply_fn):
    cfg = K.Cfg(**store.read_json(Path(run_dir) / "run.json")["cfg"])
    return cfg, step_fn or default_step(cfg), apply_fn or default_apply(cfg)


def _rewind(run_dir, step, step_fn, apply_fn, strict, actions_at_step, from_start=False):
    """World, eye and number of actions applied at `step`, rerun from the nearest earlier checkpoint."""
    run_dir, step = Path(run_dir), int(step)
    builtin = step_fn is None
    cfg, step_fn, apply_fn = _setup(run_dir, step_fn, apply_fn)
    m = store.read_json(run_dir / "manifest.json")
    log = store.read_json(run_dir / "actions.json", [])
    prints = np.fromfile(run_dir / "digests.u32", "<u4")
    first = sum(a["step"] < step for a in log)
    want = first + sum(a["step"] == step for a in log) * bool(actions_at_step)
    ck = [p for s, p in store.checkpoints(run_dir) if s <= step][:1 if from_start else None]
    for p in reversed(ck):
        try:
            (w, eye), meta = store.load_tree(p)
        except FileNotFoundError:           # a recording still being made has just thinned it out
            continue
        if meta["applied"] <= want:         # else it was taken after an action we must not include yet
            break
    else:
        raise ValueError(f"no usable checkpoint at or before step {step} in {run_dir}")
    eng = engine(step_fn, cfg)
    s, done, step0 = meta["step"], meta["applied"], m["step0"]
    w, eye = own((w, eye))

    def check(w, done):
        f, r = divmod(s - step0, SEASON)
        if r == 0 and f < len(prints) and done == sum(a["step"] < s for a in log) and int(eng.digest(w)) != prints[f]:
            made = [x for x in store.read_json(run_dir / "run.json").get("made_by", []) if x["step"] <= s][-1:]
            why = _changes(made[0], _maker(s, builtin)) if made else []
            msg = (f"{run_dir}: the rerun differs from the recording by step {s}. "
                   + (f"Since it was recorded: {'; '.join(why)}." if why else "Code, JAX version and device look the same."))
            if strict:
                raise ReplayDiverged(msg)
            print("history: " + msg)
    check(w, done)
    while True:
        while done < want and log[done]["step"] == s:
            w = _act(w, log[done]["action"], apply_fn)
            eye, _ = eng.look(w, eye)
            done += 1
        if s >= step:
            return w, eye, done, cfg
        stop = step0 + ((s - step0) // SEASON + 1) * SEASON
        n = min(step, stop, *[a["step"] for a in log[done:done + 1]]) - s
        w, eye, _ = eng.advance(w, eye, n)
        s += n
        if s == stop:
            check(w, done)
            eye, _ = eng.snap(w, eye)


def replay(run_dir, step, step_fn=None, apply_fn=None, *, strict=True, actions_at_step=True):
    """The exact world at `step`. Raises ReplayDiverged when a frame on the way does not match its recorded fingerprint
    (strict=False only prints it). God actions logged for that very step are included unless actions_at_step=False;
    recorded frames show the world before them."""
    return _rewind(run_dir, step, step_fn, apply_fn, strict, actions_at_step)[0]


def verify(run_dir, step_fn=None, apply_fn=None):
    """Rerun the whole recording from its beginning, comparing every frame's fingerprint; raises ReplayDiverged at the
    first difference. Takes as long as the simulation did. Returns the number of frames that matched."""
    m = store.read_json(Path(run_dir) / "manifest.json")
    _rewind(run_dir, m["step0"] + (m["n_frames"] - 1) * SEASON, step_fn, apply_fn, True, False, from_start=True)
    return m["n_frames"]


def _fork(run_dir, frame, new_dir):
    """Copy a recording up to and including `frame`. Finished chunks are hard links: they are never written again."""
    run_dir, new_dir = Path(run_dir), Path(new_dir)
    if new_dir.exists() and any(new_dir.iterdir()):
        raise FileExistsError(f"{new_dir} is not empty")
    (new_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    m = store.read_json(run_dir / "manifest.json")

    def link(name):
        try:
            os.link(run_dir / name, new_dir / name)
        except OSError:
            shutil.copy2(run_dir / name, new_dir / name)
    for p in m["chunks"][:frame // m["frames_per_chunk"] + 1]:
        link(p)
    for x in m["land"]:
        if x["frame"] <= frame:
            link(x["path"])
    for s, p in store.checkpoints(run_dir):
        if s <= m["step0"] + frame * SEASON:
            try:
                link(f"ckpt/{p.name}")
            except FileNotFoundError:       # thinned out this moment by a recorder at work
                pass
    for n in ("events.json", "designs.json", "cast.json", "sites.json", "peoples.json", "run.json", "digests.u32"):
        shutil.copy2(run_dir / n, new_dir / n)
    if (run_dir / "notices.json").exists():         # not in recordings from before there were any
        shutil.copy2(run_dir / "notices.json", new_dir / "notices.json")
    store.write_atomic(new_dir / "why.json", b"{}")
    return m


def _open_at(run_dir, new_dir, frame, extra, step_fn, apply_fn, strict, kw):
    """A recorder standing at `frame`, with the log's later actions up to extra's step scheduled again."""
    run_dir = Path(run_dir)
    m = store.read_json(run_dir / "manifest.json")
    at = m["step0"] + frame * SEASON
    w, eye, done, cfg = _rewind(run_dir, at, step_fn, apply_fn, strict, False)
    log = store.read_json(run_dir / "actions.json", [])
    if new_dir is not None:
        m = _fork(run_dir, frame, new_dir)
        m.update(why="why.json", branch={"of": run_dir.name, "step": extra["step"] if extra else at,
                                   "action": extra and extra["action"]})
        log = [a for a in log if a["step"] <= extra["step"]] + ([extra] if extra["action"] is not None else [])
    else:
        for s, p in store.checkpoints(run_dir):
            if s > at:
                p.unlink()
    return Recorder(None, cfg, new_dir or run_dir, step_fn=step_fn, apply_fn=apply_fn, **kw,
                    _from=dict(w=w, eye=eye, frame=frame, applied=done, actions=log, manifest=m))


def branch(run_dir, step, action, new_dir, *, step_fn=None, apply_fn=None, strict=True, **recorder_options):
    """A new recording with the same history up to `step`, where `action` is applied (after any action already logged
    there); None applies nothing. Returns its Recorder standing at `step`; later actions of the original are left out."""
    m = store.read_json(Path(run_dir) / "manifest.json")
    step = int(step)
    if not m["step0"] <= step:
        raise ValueError("cannot branch before the start")
    frame = min((step - m["step0"]) // SEASON, m["n_frames"] - 1)
    action = None if action is None else _plain(action)
    new_dir = Path(new_dir)
    ours = not new_dir.exists()
    if not ours and any(new_dir.iterdir()):
        raise FileExistsError(f"{new_dir} is not empty")
    rec = None
    try:
        rec = _open_at(run_dir, new_dir, frame, {"step": step, "action": action}, step_fn, apply_fn, strict, recorder_options)
        rec.run(step - rec.step)
        rec._due()
    except BaseException:                    # refused action, diverged replay: leave nothing half made behind
        if rec:
            rec._stop()
        for p in new_dir.glob("*") if new_dir.exists() else ():
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        if ours and new_dir.exists():
            new_dir.rmdir()
        raise
    return rec


def resume(run_dir, *, step_fn=None, apply_fn=None, strict=True, **recorder_options):
    """Carry on with a recording, also after a crash: starts from its last published frame."""
    m = store.read_json(Path(run_dir) / "manifest.json")
    return _open_at(run_dir, None, m["n_frames"] - 1, None, step_fn, apply_fn, strict, recorder_options)
