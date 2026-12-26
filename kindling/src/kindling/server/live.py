"""The planet that is running now. One thread owns the recorder and does everything that touches the living world, in the
order it was asked. A second one answers slow questions about the past (counterfactuals, close looks at old weeks) from
the files, so the planet keeps turning meanwhile."""
import collections
import queue
import re
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEASON = 13                         # weeks per frame, core.config.STEPS_PER_SEASON
SLOWEST, FASTEST = .05, 1000.       # seasons per second
PENDING = 32                        # questions waiting at most, of each sort


class Busy(ValueError):
    pass


class Live:
    """say(msg) is called from any thread with every message meant for all viewers. A request's `reply(msg)` goes to the
    one who asked."""

    def __init__(self, backend, runs, *, speed=4., say=lambda msg: None, publish_s=.5, until_frames=None, ckpt_every=8):
        self.backend, self.runs, self.say = backend, Path(runs), say
        self.speed, self.paused, self.until = speed, False, until_frames
        self.rec, self.run_dir, self.busy, self.error = None, None, None, None
        self.cfg = backend.cfg                              # sizes of the run on show; an opened recording brings its own
        self.frames = 0                                     # published frames of the current run
        self._opts = dict(publish_s=publish_s, ckpt_every=ckpt_every)
        self._q = queue.Queue(PENDING)
        self._side = ThreadPoolExecutor(1, "questions")
        self._asked = 0
        self._lock = threading.Lock()
        self._moving = set()                                # sizes whose weekly step has been compiled in this process
        self._next, self._seen = 0., collections.deque(maxlen=12)
        self._past = collections.OrderedDict()              # (run, step) -> world, the last two looked at
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._main, name="planet", daemon=True)

    # --- from outside ---------------------------------------------------------------------------------------------------
    def start(self, first, **kw):
        """first: "new" with seed and causes, or "open" with name."""
        self._q.put((first, kw, self.say))
        self._thread.start()

    def ask(self, what, reply, **kw):
        """Queue a request. Raises Busy when too much is waiting already."""
        if what == "why" and self.run_dir is None:
            raise Busy("there is no planet yet")
        if what in ("why", "drafts") or (what == "detail" and self._is_past(kw["step"])):
            with self._lock:
                if self._asked >= PENDING // 4:
                    raise Busy("still working on earlier questions; ask again in a moment")
                self._asked += 1
            try:
                self._side.submit(self._answer, what, reply, kw, self.run_dir)
            except RuntimeError:                                # shutting down
                raise Busy("the server is closing") from None
            return
        try:
            self._q.put_nowait((what, kw, reply))
        except queue.Full:
            raise Busy("the planet has not caught up with earlier requests; try again in a moment") from None

    def stop(self, timeout=60):
        """Finish the season under way and close the recording."""
        self._stop.set()
        self._side.shutdown(wait=False, cancel_futures=True)
        if self._thread.ident:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def state(self):
        rec = self.rec
        pace = 0.
        seen = list(self._seen)
        if len(seen) > 1 and not self.paused and time.monotonic() - seen[-1][0] < 5:
            pace = (seen[-1][1] - seen[0][1]) / max(seen[-1][0] - seen[0][0], 1e-3)
        return {"run": self.run_dir.name if self.run_dir else None, "frame": self.frames - 1, "step": rec.step if rec else None,
                "paused": self.paused, "speed": self.speed, "pace": round(pace, 2), "busy": self.busy, "error": self.error}

    def _is_past(self, step):
        rec = self.rec
        return step is not None and rec is not None and step < rec.step

    # --- the planet's thread ----------------------------------------------------------------------------------------------
    def _main(self):
        warmed = None
        while not self._stop.is_set():
            wait = self._wait()
            try:
                what, kw, reply = self._q.get(timeout=wait) if wait > 0 else self._q.get_nowait()
            except queue.Empty:
                if wait <= 0 or (self._running() and self._wait() <= 0):
                    self._season()
                continue
            self._do(what, kw, reply)
            if self.rec and warmed != self.cfg and not self._stop.is_set():
                warmed = self.cfg
                try:
                    self._side.submit(self._warm, self.cfg)
                except RuntimeError:                            # shutting down
                    pass
        if self.rec:
            try:
                self.rec.close()
            except Exception:
                traceback.print_exc()

    def _running(self):
        return self.rec is not None and not self.paused and not self.error

    def _wait(self):
        """Seconds until the next season is due."""
        return min(max(self._next - time.monotonic(), 0), .25) if self._running() else .25

    def _season(self):
        now = time.monotonic()
        # a planet that cannot keep the pace does not try to make up for it later
        self._next = max(self._next, now - .5) + (0 if self.speed is None else 1 / self.speed)
        try:
            self._first_season() if self.cfg not in self._moving else self.rec.run_frames(1)
        except Exception as e:
            if not self.backend.is_bad_action(e):
                return self._broken(e)
            self.say({"notice": str(e)[:500]})                  # planned for this week, but it makes no sense any more
        if self.until and (self.rec.step - self.rec.step0) // SEASON >= self.until:
            self._pause(True)
            self.say({"notice": "The planned time is over. Press play to go on."})
            self.until = None

    def _first_season(self):
        """Compiling can take minutes on a small machine, so say what is going on."""
        self._work("Setting the planet in motion. The first time takes a minute or more")
        try:
            self.rec.run_frames(1)
            self._moving.add(self.cfg)
        finally:
            self.busy = None
            self._tell()

    def _broken(self, e):
        traceback.print_exc()
        self.error = f"The simulation stopped: {type(e).__name__}: {e}"[:500]
        self.say({"error": self.error})
        self._tell()

    def _tell(self):
        self.say({"status": self.state()})

    def _do(self, what, kw, reply):
        try:
            getattr(self, "_do_" + what)(reply=reply, **kw)
        except Exception as e:
            text = self._explain(e)
            reply({"error": text, "about": what})
            if self.rec is None:                                # whoever waits for the first planet should know
                self.error = text
        finally:
            if self.busy:
                self.busy = None
                self._tell()

    def _explain(self, e):
        if isinstance(e, self.backend.refusal):
            return str(e)[:500]
        traceback.print_exc()
        return f"{type(e).__name__}: {e}"[:500]

    def _work(self, text):
        self.busy = text
        self._tell()

    # recordings
    def _free_dir(self, stem):
        self.runs.mkdir(parents=True, exist_ok=True)
        k = 1
        while True:
            d = self.runs / (stem if k == 1 else f"{stem}-{k}")
            try:
                d.mkdir()                                       # whoever makes it owns it
                return d
            except FileExistsError:
                k += 1

    def _options(self, d):
        return dict(self._opts, on_frame=lambda n: self._published(d, n))

    def _published(self, d, n):
        """From the recorder's writer thread."""
        if d == self.run_dir and n != self.frames:
            self.frames = n
            self._seen.append((time.monotonic(), n))
            self.say({"frame": n - 1})

    def _take(self, rec, d, frame, news):
        """Make this recording the current one. Viewers are told the last frame they may keep, then the newest one."""
        old, self.rec = self.rec, rec
        rec.flush()
        self.run_dir, self.frames, self.error, self.cfg = d, rec.n_frames, None, getattr(rec, "cfg", self.backend.cfg)
        self._seen.clear()
        self._next = 0.
        self.say({**news, "run": d.name})
        self.say({"frame": frame})
        if rec.n_frames - 1 != frame:
            self.say({"frame": rec.n_frames - 1})
        if old:
            try:
                old.close()
            except Exception:
                traceback.print_exc()

    def _do_new(self, reply, seed, causes=None):
        over = self.backend.causes(causes)                      # say no before anything is made
        d = self._free_dir(f"seed{seed}")
        self._work("Growing a planet")
        try:
            rec = self.backend.grow(seed, over, d, **self._options(d))
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        self.paused = False
        self._take(rec, d, 0, {"new": {"seed": seed, "causes": over}})

    def _do_open(self, reply, name):
        d = self.runs / name
        if not (d / "manifest.json").is_file():
            raise ValueError(f"there is no recording called {name}")
        if d == self.run_dir:
            return reply({"opened": name})
        self._work("Opening a recording")
        rec = self.backend.resume(d, **self._options(d))
        self.paused = True                                      # looking first; play carries it on
        self._take(rec, d, 0, {"opened": name})

    # meddling
    def _do_god(self, reply, action, at_step=None):
        past = at_step is not None and self._is_past(at_step)
        rec = self.rec if past else self._need()                # a planet that broke down can still be taken back
        a, ignored = self.backend.clean(action, self.cfg.n_cells)
        note = {"ignored": ignored} if ignored else {}
        if at_step is not None and at_step > rec.step:
            rec.schedule(at_step, a)
            return reply({"god": a, "at_step": at_step, "planned": True, **note})
        if not past:
            rec.act(a)
            reply({"god": a, "at_step": rec.step, **note})
            if self.paused:
                self._see()
            return
        step = max(int(at_step), rec.step0)
        self._work("Rewriting history")
        if not self.error:
            rec.flush()
        stem = re.sub(r"-b(-\d+)?$", "", self.run_dir.name)
        d = self._free_dir(f"{stem}-b")
        new = None
        try:
            new = self.backend.branch(self.run_dir, step, a, d, **self._options(d))
            new.run_frames(1)
        except BaseException:
            if new:
                try:
                    new.close()
                except Exception:
                    traceback.print_exc()
            shutil.rmtree(d, ignore_errors=True)                # the planet as it was goes on
            raise
        came_from, fork = self.run_dir.name, (step - rec.step0) // SEASON
        self._take(new, d, fork, {"branch": {"of": came_from, "step": step, "frame": fork}})
        reply({"god": a, "at_step": step, **note})

    def _see(self):
        """While paused, one season passes after each deed, so that its first consequences show."""
        self.rec.run_frames(1)
        self.rec.flush()
        self._published(self.run_dir, self.rec.n_frames)
        self._tell()

    # pace
    def _do_pause(self, reply, on):
        self._pause(on)

    def _pause(self, on):
        if self.rec and on and not self.paused:
            self.rec.flush()                                    # nothing already simulated stays unseen
            self._published(self.run_dir, self.rec.n_frames)
        self.paused = on
        self._seen.clear()
        self._next = 0.
        self._tell()

    def _do_speed(self, reply, x):
        self.speed = None if x is None else min(max(float(x), SLOWEST), FASTEST)
        self._next = 0.
        self._tell()

    def _need(self):
        if self.rec is None:
            raise ValueError("there is no planet yet")
        if self.error:
            raise ValueError(self.error)
        return self.rec

    # questions
    def _do_detail(self, reply, step, cell, radius_km):
        rec = self._need()
        rec.flush()                                             # designs and names of this week must be in the files
        reply({"detail": self.backend.detail(rec.world, self.run_dir, cell, radius_km)})

    def _answer(self, what, reply, kw, run_dir):
        try:
            if what == "why":
                event = kw["event"]
                reply({"why": {**self.backend.why(run_dir, event, self._thinking(event)), "id": event, "run": run_dir.name}})
            elif what == "drafts":
                reply({"drafts": self.backend.drafts(kw["key"], kw["n"])})
            else:
                key = (run_dir, kw["step"])
                if key not in self._past:
                    self._past[key] = self.backend.world_at(run_dir, kw["step"])
                    while len(self._past) > 2:
                        self._past.popitem(last=False)
                reply({"detail": self.backend.detail(self._past[key], run_dir, kw["cell"], kw["radius_km"])})
        except Exception as e:
            reply({"error": self._explain(e), "about": what})
        finally:
            with self._lock:
                self._asked -= 1

    def _thinking(self, event):
        """For slow answers: how far along, twice a second at most, to everyone."""
        last = [0.]

        def tell(share, text):
            if time.monotonic() - last[0] > .5:
                last[0] = time.monotonic()
                self.say({"thinking": {"about": "why", "id": event, "share": round(float(share), 3), "text": str(text)[:300]}})
        return tell

    def _warm(self, cfg):
        try:
            self.backend.warm(cfg)
        except Exception:                                       # the first action will just be slower
            traceback.print_exc()
