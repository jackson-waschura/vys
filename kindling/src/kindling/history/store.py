"""Bytes on disk: atomic files, frame chunks, checkpoints."""
import dataclasses
import gzip
import importlib
import json
import os
import re
import zipfile
import zlib
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np


def write_atomic(path, data):
    """Readers see the old file or the new one, never half of one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _numbers(x):
    """numpy and JAX values as plain ones, without rounding."""
    if isinstance(x, (np.generic, np.ndarray, jax.Array)):
        return np.asarray(x).tolist()
    raise TypeError(f"{type(x).__name__} cannot go into JSON")


def dumps(x) -> bytes:
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=_numbers).encode()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_bytes())
    except FileNotFoundError:
        return default


# --- frames ---------------------------------------------------------------------------------------------------------

def pack_rows(rows) -> bytes:
    return np.uint16(len(rows)).astype("<u2").tobytes() + np.ascontiguousarray(rows, "<f4").tobytes()


class ChunkWriter:
    """Compresses frames as they come. A growing chunk can be written out at any time at no extra compression cost,
    because the compressor is forked rather than restarted."""

    def __init__(self, root, per_chunk, level=6):
        self.root, self.per, self.level = Path(root), per_chunk, level
        self.done = []           # chunk paths, the last one possibly still growing
        self.k = 0               # frames in the open chunk
        self.dirty = False
        self.bytes = 0           # compressed size of closed chunks
        self._start()

    def _start(self):
        self.z = zlib.compressobj(self.level, zlib.DEFLATED, 31, 9)
        self.buf, self.prev, self.k = [], None, 0

    def add(self, fields, sites, cast):
        if self.k == 0:
            self.done.append(f"chunk_{len(self.done):05d}.bin")
        delta = fields if self.k == 0 else fields - self.prev      # uint8 wraps, which is what the format wants
        self.prev = fields
        for b in (np.ascontiguousarray(delta).data, pack_rows(sites), pack_rows(cast)):
            self.buf.append(self.z.compress(b))
        self.k += 1
        self.dirty = True
        if self.k == self.per:
            self.flush()
            self._start()

    def flush(self):
        if not self.dirty:
            return
        full = self.k == self.per
        data = b"".join(self.buf) + (self.z if full else self.z.copy()).flush()
        write_atomic(self.root / self.done[-1], data)
        self.bytes += len(data) if full else 0
        self.dirty = False


def read_chunk(path, count, n_cells, n_fields, site_w, cast_w):
    """[(fields uint8 [F,C] absolute, site rows, cast rows)] for the first `count` frames."""
    b = gzip.decompress(Path(path).read_bytes())
    out, o, prev = [], 0, None
    for _ in range(count):
        f = np.frombuffer(b, np.uint8, n_fields * n_cells, o).reshape(n_fields, n_cells)
        o += f.size
        prev = f if prev is None else prev + f
        rows = []
        for w in (site_w, cast_w):
            n = int(np.frombuffer(b, "<u2", 1, o)[0])
            rows.append(np.frombuffer(b, "<f4", n * w, o + 2).reshape(n, w))
            o += 2 + 4 * n * w
        out.append((prev, *rows))
    return out


def pack_land(height, plate, river, down=None, fine=None) -> bytes:
    """down and fine come together or not at all, as in recordings from before there were any."""
    parts = [np.asarray(height).astype("<i2"), np.asarray(plate, np.uint8), np.asarray(river, np.uint8)]
    if down is not None:
        parts += [np.asarray(down, np.uint8), np.asarray(fine).astype(np.uint8)]
    return gzip.compress(b"".join(x.tobytes() for x in parts), 6, mtime=0)


def read_land(path, n_cells=None):
    """height m (int16), plate, river 0..255, and unless it is an old file: down 0..3 (which neighbour in grid.nbr takes the
    water, 255 none) and fine (int8, 1/256 m to add to height)."""
    b = gzip.decompress(Path(path).read_bytes())
    # six faces of n x n cells, 4 or 6 bytes each: only one of the two gives a whole n
    C = n_cells or next(c for c in (len(b) // 4, len(b) // 6) if c % 6 == 0 and round((c / 6) ** .5) ** 2 * 6 == c)
    out = {"height": np.frombuffer(b, "<i2", C), "plate": np.frombuffer(b, np.uint8, C, 2 * C),
           "river": np.frombuffer(b, np.uint8, C, 3 * C)}
    if len(b) >= 6 * C:
        out |= {"down": np.frombuffer(b, np.uint8, C, 4 * C), "fine": np.frombuffer(b, np.int8, C, 5 * C)}
    return out


# --- checkpoints ----------------------------------------------------------------------------------------------------
# A pytree becomes an npz of its leaves plus a JSON outline of the containers, so loading never unpickles anything.

def _outline(x, leaves):
    if x is None:
        return {"t": "none"}
    if dataclasses.is_dataclass(x):
        c = type(x)
        return {"t": "struct", "c": [c.__module__, c.__qualname__],
                "f": {f.name: _outline(getattr(x, f.name), leaves) for f in dataclasses.fields(x)}}
    if isinstance(x, dict):
        assert all(isinstance(k, (str, int)) for k in x), "checkpoint dict keys must be str or int"
        return {"t": "dict", "f": [[k, _outline(v, leaves)] for k, v in x.items()]}
    if isinstance(x, (list, tuple)):
        named = [type(x).__module__, type(x).__qualname__] if hasattr(x, "_fields") else None
        return {"t": type(x).__name__ if not named else "named", "c": named, "f": [_outline(v, leaves) for v in x]}
    leaves.append(x)
    key = isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jax.dtypes.prng_key)
    return {"t": "key", "i": len(leaves) - 1, "impl": str(jax.random.key_impl(x))} if key else {"t": "leaf", "i": len(leaves) - 1}


def _class(c):
    mod, name = c
    assert mod.split(".")[0] in ("kindling", "optax"), f"refusing to load type {mod}.{name}"
    o = importlib.import_module(mod)
    for part in name.split("."):
        o = getattr(o, part)
    return o


def _rebuild(o, get):
    t = o["t"]
    if t == "none":
        return None
    if t == "struct":
        c, f = _class(o["c"]), {k: _rebuild(v, get) for k, v in o["f"].items()}
        return getattr(c, "from_old", lambda f: c(**f))(f)
    if t == "dict":
        return {k: _rebuild(v, get) for k, v in o["f"]}
    if t == "named":
        return _class(o["c"])(*[_rebuild(v, get) for v in o["f"]])
    if t in ("list", "tuple"):
        return {"list": list, "tuple": tuple}[t](_rebuild(v, get) for v in o["f"])
    x = jnp.asarray(get(o["i"]))
    return jax.random.wrap_key_data(x, impl=o["impl"]) if t == "key" else x


def save_tree(path, tree, **meta):
    leaves = []
    outline = _outline(tree, leaves)
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("outline.json", dumps({"tree": outline, "meta": meta}))
        for i, x in enumerate(leaves):
            if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jax.dtypes.prng_key):
                x = jax.random.key_data(x)
            with z.open(f"{i:05d}.npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asarray(x), allow_pickle=False)
    os.replace(tmp, path)
    return path.stat().st_size


def tree_meta(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("outline.json"))["meta"]


def load_tree(path):
    """(tree, meta)"""
    with np.load(path, allow_pickle=False) as z:
        head = json.loads(z.zip.read("outline.json"))
        return _rebuild(head["tree"], lambda i: z[f"{i:05d}"]), head["meta"]


def checkpoints(run_dir):
    """Sorted [(step, path)]"""
    out = [(int(m[1]), p) for p in (Path(run_dir) / "ckpt").glob("*.npz") if (m := re.match(r"(\d+)\.npz$", p.name))]
    return sorted(out)


def thin(run_dir, keep, max_bytes=float("inf")):
    """Drop checkpoints until at most `keep` are left and they fit in max_bytes (but never fewer than three). Goes for the one whose loss lengthens a rerun least, minding old times
    somewhat less than recent ones; the first and the newest two always stay."""
    ck = checkpoints(run_dir)
    size = {p: p.stat().st_size for _, p in ck}
    while len(ck) > 3 and (len(ck) > keep or sum(size[p] for _, p in ck) > max_bytes):
        now = ck[-1][0]
        gap = lambda i: (ck[i + 1][0] - ck[i - 1][0]) / (now - ck[i][0] + (now - ck[0][0]) * .25) ** .5
        i = min(range(1, len(ck) - 2), key=gap)
        ck.pop(i)[1].unlink(missing_ok=True)
