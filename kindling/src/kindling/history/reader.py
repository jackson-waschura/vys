"""Read a recording back in Python: tests, the server and analysis use it. Follows a growing one with `refresh()`."""
import collections
import dataclasses
from pathlib import Path
import numpy as np
from . import store


@dataclasses.dataclass
class Frame:
    i: int
    step: int
    bytes: np.ndarray        # uint8 [F, C]
    sites: np.ndarray        # float32 [n, len(site_fields)]
    cast: np.ndarray         # float32 [n, len(person_fields)]
    _m: dict

    def field(self, name):
        """Decoded values [C] of one field."""
        k = next(i for i, f in enumerate(self._m["fields"]) if f["name"] == name)
        return decode(self.bytes[k], self._m["fields"][k])

    def site(self, name):
        return self.sites[:, self._m["site_fields"].index(name)]

    def person(self, name):
        return self.cast[:, self._m["person_fields"].index(name)]


def decode(b, f):
    b = b.astype(np.float32)
    if f["log"]:
        return np.where(b == 0, 0, f["lo"] * (f["hi"] / f["lo"]) ** (b / 255)).astype(np.float32)
    return f["lo"] + (f["hi"] - f["lo"]) * b / 255


class Recording:
    def __init__(self, run_dir, cache_chunks=8):
        self.dir, self._cache, self._size = Path(run_dir), collections.OrderedDict(), cache_chunks
        self.refresh()

    def refresh(self):
        """Look again at the manifest. Returns the number of frames now readable."""
        self.manifest = store.read_json(self.dir / "manifest.json")
        if self.manifest is None:
            raise FileNotFoundError(f"no recording in {self.dir}")
        self._json = {}
        return len(self)

    def __len__(self):
        return self.manifest["n_frames"]

    def step(self, i):
        return self.manifest["step0"] + i * self.manifest["steps_per_frame"]

    def _chunk(self, c):
        m = self.manifest
        count = min(m["frames_per_chunk"], len(self) - c * m["frames_per_chunk"])
        if (c, count) not in self._cache:
            self._cache[c, count] = store.read_chunk(self.dir / m["chunks"][c], count, 6 * m["n_face"] ** 2, len(m["fields"]),
                                                     len(m["site_fields"]), len(m["person_fields"]))
            while len(self._cache) > self._size:
                self._cache.popitem(last=False)
        self._cache.move_to_end((c, count))
        return self._cache[c, count]

    def frame(self, i) -> Frame:
        i = range(len(self))[i]
        c, k = divmod(i, self.manifest["frames_per_chunk"])
        return Frame(i, self.step(i), *self._chunk(c)[k], self.manifest)

    def land(self, i):
        """The ground as it was drawn at frame i; see `store.read_land`."""
        i = range(len(self))[i]
        return store.read_land(self.dir / [x for x in self.manifest["land"] if x["frame"] <= i][-1]["path"], 6 * self.manifest["n_face"] ** 2)

    def _load(self, name):
        if name not in self._json:
            x = store.read_json(self.dir / f"{name}.json", {})
            self._json[name] = {int(k): v for k, v in x.items()} if isinstance(x, dict) else x
        return self._json[name]

    events = property(lambda s: s._load("events"))
    designs = property(lambda s: {d["id"]: d for d in s._load("designs")})
    cast = property(lambda s: s._load("cast"))
    sites = property(lambda s: s._load("sites"))
    peoples = property(lambda s: s._load("peoples"))
    why = property(lambda s: s._load("why"))
    actions = property(lambda s: store.read_json(s.dir / "actions.json", []))

    def size(self):
        """Bytes on disk by kind."""
        out = collections.Counter()
        for p in self.dir.rglob("*"):
            if p.is_file():
                out[p.parent.name if p.parent != self.dir else p.name.split("_")[0].split(".")[0]] += p.stat().st_size
        return dict(out)
