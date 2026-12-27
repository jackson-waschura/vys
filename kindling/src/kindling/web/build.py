"""Compile traced functions to one WebAssembly module, and run modules under Node for checking."""
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import jax
import numpy as np
from . import emit, ir

sys.setrecursionlimit(20000)          # long unrolled chains are read depth first
HERE = Path(__file__).parent
FLAGS = ["-O3", "-std=c11", "-msimd128", "-mbulk-memory", "-mnontrapping-fptoint", "-msign-ext", "-fwrapv", "-fno-strict-aliasing",
         "-fno-math-errno", "-nostdlib", "-Wno-pass-failed", "-Wno-unknown-attributes", "-Wno-parentheses-equality", "-Wno-tautological-compare",
         "-Wl,--no-entry", "-Wl,-z,stack-size=65536", "-Wl,--gc-sections"]


@functools.lru_cache(maxsize=1)
def compiler():
    """A clang that can write wasm32: $KINDLING_WASM_CC, the system's, or the one inside `uv pip install ziglang`."""
    tries = [os.environ["KINDLING_WASM_CC"].split()] if os.environ.get("KINDLING_WASM_CC") else []
    if shutil.which("clang") and shutil.which("wasm-ld"):
        tries.append(["clang", "--target=wasm32-unknown-unknown", "-ffreestanding"])
    tries.append([sys.executable, "-m", "ziglang", "cc", "--target=wasm32-freestanding"])
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.c").write_text("#include <stdint.h>\n__attribute__((export_name(\"f\"))) int32_t f(void) { return 1; }\n")
        for t in tries:
            r = subprocess.run([*t, "-O1", "-nostdlib", "-Wl,--no-entry", f"{d}/t.c", "-o", f"{d}/t.wasm"], capture_output=True)
            if r.returncode == 0:
                return t
    raise RuntimeError("no C compiler for wasm32; run: uv pip install ziglang")


def cc(source, out, flags=(), names=False, tables=None):
    out = Path(out)
    c = out.with_suffix(".c")
    c.write_text(source)
    extra = []
    if tables:
        b, t = out.with_suffix(".tables"), out.with_suffix(".s")
        text, blob = tables(str(b))
        b.write_bytes(blob)
        t.write_text(text)
        extra = [str(t)] if blob else []
    r = subprocess.run([*compiler(), *FLAGS, *([] if names else ["-Wl,--strip-all"]), *flags, "-I", str(HERE), str(c), *extra, "-o", str(out)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("clang failed:\n" + r.stderr[:4000])
    if extra and not names:
        b.unlink()
    return out


def spec(x):
    """shape and dtype of a leaf in memory: keys are uint32 pairs, bools are bytes."""
    if jax.numpy.issubdtype(x.dtype, jax.dtypes.prng_key):
        return (*x.shape, 2), np.dtype(np.uint32)
    return tuple(x.shape), np.dtype(x.dtype)


def nbytes(s):
    return int(np.prod(s[0], dtype=np.int64)) * s[1].itemsize


def key_names(tree):
    return [jax.tree_util.keystr(p, simple=True, separator=".") for p, _ in jax.tree_util.tree_flatten_with_path(tree)[0]]


class WebModule:
    """State shared by all entry points, plus inputs and outputs of each.

        m = WebModule()
        m.state("w", world)                       # a pytree of arrays or ShapeDtypeStructs
        m.entry("step", fn, reads=["w"], writes=["w"])            # fn(w) -> w
        m.entry("frame", fn, reads=["w"], outs="frame")           # fn(w) -> pytree, placed in memory
        m.entry("create", fn, args=dict(seed=...), writes=["w"])
    """

    def __init__(self):
        self.mod, self.states, self.entries, self.regions, self.outs = emit.Module(), {}, {}, {}, {}

    def _region(self, name, tree):
        leaves, treedef = jax.tree.flatten(tree)
        specs = [spec(x) for x in leaves]
        start = self.mod.fixed_size
        locs = [self.mod.place(nbytes(s)) for s in specs]
        self.regions[name] = dict(start=start, end=self.mod.fixed_size, leaves=[
            dict(name=n, dtype=str(s[1]), shape=list(s[0]), at=l.buf.at) for n, s, l in zip(key_names(tree), specs, locs)])
        return dict(leaves=[jax.ShapeDtypeStruct(x.shape, x.dtype) for x in leaves], def_=treedef, locs=locs, specs=specs)

    def state(self, name, tree):
        self.states[name] = self._region(name, tree)

    def entry(self, name, fn, reads=(), writes=(), args=None, outs=None, cold=False):
        """fn(*reads, **args) must return a tuple (*writes, outs) (or the single thing if there is only one)."""
        st = [self.states[r] for r in reads]
        a = self._region(f"{name}.in", args) if args else None
        trees = [*st, *([a] if a else [])]
        sizes = [len(t["leaves"]) for t in trees]
        box = {}

        def flat(*xs):
            parts, i = [], 0
            for t, k in zip(trees, sizes):
                parts.append(jax.tree.unflatten(t["def_"], xs[i:i + k]))
                i += k
            r = fn(*parts[:len(st)], **(parts[-1] if a else {}))
            r = r if isinstance(r, tuple) and len(writes) + bool(outs) != 1 else (r,)
            assert len(r) == len(writes) + bool(outs), f"{name}: expected {len(writes) + bool(outs)} results, got {len(r)}"
            if outs:
                box["outs"] = jax.tree.map(lambda x: jax.ShapeDtypeStruct(np.shape(x), jax.numpy.result_type(x)), r[-1])
            leaves = []
            for w, x in zip(writes, r):
                l = jax.tree.leaves(x)
                want = self.states[w]["leaves"]
                assert len(l) == len(want), f"{name}: {w} changed its structure"
                for n, p, q in zip(key_names(x), l, want):
                    if np.shape(p) != q.shape:
                        raise ValueError(f"{name}: {w}.{n} changed shape from {q.shape} to {np.shape(p)}")
                    leaves.append(p if jax.numpy.issubdtype(jax.numpy.result_type(p), jax.dtypes.prng_key) else jax.numpy.asarray(p, q.dtype))
            return [*leaves, *(jax.tree.leaves(r[-1]) if outs else [])]
        body = ir.read(flat, *[x for t in trees for x in t["leaves"]])
        locs = [l for t in trees for l in t["locs"]]
        free = [r in writes for r, t in zip(reads, st) for _ in t["leaves"]] + [False] * (len(a["leaves"]) if a else 0)
        targets = [l for w in writes for l in self.states[w]["locs"]]
        if outs:
            o = self.outs.get(outs) or self._region(outs, box["outs"])       # two entries may answer in the same place
            assert o["specs"] == [spec(x) for x in jax.tree.leaves(box["outs"])], f"{name}: {outs} already has another shape"
            self.outs[outs] = o
            targets += o["locs"]
        for v, s in zip(body.outs, [s for w in writes for s in self.states[w]["specs"]] + (o["specs"] if outs else [])):
            assert (v.shape, v.dtype) == s, f"{name}: a result is {v}, its place is {s}"
        tidy = [(l, int(np.prod(s[0], dtype=np.int64))) for w in writes for l, s in zip(self.states[w]["locs"], self.states[w]["specs"])
                if s[1] == np.float32]
        self.mod.entry(name, body, locs, free, targets, cold, [t for t in tidy if t[1]])
        self.entries[name] = dict(reads=list(reads), writes=list(writes), args=f"{name}.in" if a else None, outs=outs, ops=dict(ir.count(body)))

    def build(self, path, flags=(), names=False, meta=None):
        """Writes path (.wasm), a .json layout beside it and returns the layout."""
        src = self.mod.source()
        cc(src, path, flags, names, self.mod.tables)
        layout = dict(meta or {}, memory=self.mod.total, constants=sum(len(d) for _, d in self.mod.consts.values()), regions=self.regions, entries=self.entries)
        Path(path).with_suffix(".json").write_text(json.dumps(layout, separators=(",", ":")))
        return layout


# ---- running under Node ------------------------------------------------------------------------------------------------

_RUN = r"""
const fs = require('fs');
const job = JSON.parse(fs.readFileSync(process.argv[2]));
const m = new WebAssembly.Module(fs.readFileSync(job.wasm));
const x = new WebAssembly.Instance(m, {}).exports, base = x.memory_base();
const mem = () => new Uint8Array(x.memory.buffer);
const parts = [], ms = [];
for (const c of job.calls) {
  if (c.set) mem().set(fs.readFileSync(c.set), base + c.at);
  if (c.call) { const t = performance.now(); for (let i = 0; i < (c.times || 1); i++) x[c.call](); ms.push((performance.now() - t) / (c.times || 1)); }
  if (c.get !== undefined) parts.push(Buffer.from(mem().slice(base + c.get, base + c.end)));
}
fs.writeFileSync(job.out, Buffer.concat(parts));
fs.writeFileSync(job.out + '.json', JSON.stringify({ ms, pages: x.memory.buffer.byteLength }));
"""


def node(wasm, calls, node_flags=()):
    """Run a list of {set: bytes, at} / {call, times} / {get, end} in one instance. Returns (list of bytes read, ms per call)."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "run.cjs").write_text(_RUN)
        js, sizes = [], []
        for i, c in enumerate(calls):
            c = dict(c)
            if "set" in c:
                (d / f"in{i}").write_bytes(c["set"])
                c["set"] = str(d / f"in{i}")
            if "get" in c:
                sizes.append(c["end"] - c["get"])
            js.append(c)
        (d / "job.json").write_text(json.dumps(dict(wasm=str(wasm), calls=js, out=str(d / "out"))))
        r = subprocess.run(["node", *node_flags, str(d / "run.cjs"), str(d / "job.json")], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError("node failed:\n" + r.stderr[-3000:])
        data, info = (d / "out").read_bytes(), json.loads((d / "out.json").read_text())
    out, i = [], 0
    for n in sizes:
        out.append(data[i:i + n])
        i += n
    return out, info["ms"]


def raw(x):
    if hasattr(x, "dtype") and jax.numpy.issubdtype(x.dtype, jax.dtypes.prng_key):
        x = jax.random.key_data(x)
    return np.array(x, order="C")


def pack(region, tree):
    """Bytes of a region holding this tree."""
    buf = np.zeros(region["end"] - region["start"], np.uint8)
    for l, x in zip(region["leaves"], jax.tree.leaves(tree)):
        b = raw(x).astype(l["dtype"])
        assert list(b.shape) == l["shape"], (l["name"], b.shape, l["shape"])
        i = l["at"] - region["start"]
        buf[i:i + b.nbytes] = np.frombuffer(b.tobytes(), np.uint8)
    return buf.tobytes()


def unpack(region, data, tree=None):
    """Arrays by leaf, or put back into the shape of `tree` (keys stay raw)."""
    out = []
    for l in region["leaves"]:
        t = np.dtype(l["dtype"])
        n = int(np.prod(l["shape"], dtype=np.int64))
        out.append(np.frombuffer(data, t, n, l["at"] - region["start"]).reshape(l["shape"]))
    return out if tree is None else jax.tree.unflatten(jax.tree.structure(tree), out)


def compile_and_run(fn, *args, times=1, keep=None, node_flags=()):
    """fn(*args) computed by WebAssembly in Node. Returns (result pytree of numpy arrays, ms per call)."""
    m = WebModule()
    shapes = jax.eval_shape(lambda: args)
    m.entry("run", lambda a: fn(*a), args=dict(a=list(shapes)), outs="out")
    with tempfile.TemporaryDirectory() as d:
        w = Path(keep or d) / "f.wasm"
        lay = m.build(w, names=bool(keep))
        i, o = lay["regions"]["run.in"], lay["regions"]["out"]
        data, ms = node(w, [dict(set=pack(i, list(args)), at=i["start"]), dict(call="run", times=times), dict(get=o["start"], end=o["end"])], node_flags)
    return unpack(o, data[0], jax.eval_shape(fn, *args)), ms[0]


def compare(fn, *args, rtol=2e-6, atol=1e-6, **kw):
    """Largest error of the compiled function against JAX; raises if ints or bools differ or floats leave the tolerance."""
    want = jax.tree.map(raw, jax.jit(fn)(*args))
    got, ms = compile_and_run(fn, *args, **kw)
    worst = 0.
    names = key_names(want)
    for n, a, b in zip(names, jax.tree.leaves(want), jax.tree.leaves(got)):
        assert a.shape == b.shape and a.dtype == b.dtype, (n, a.shape, b.shape, a.dtype, b.dtype)
        if a.dtype.kind == "f":
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            with np.errstate(all="ignore"):
                err = np.where(same, 0, np.abs(a - b) / (atol + rtol * np.abs(a)))
            err = np.where(np.isnan(err), np.inf, err)
            e = float(err.max()) if err.size else 0.
            if e > 1:
                i = np.unravel_index(int(np.argmax(err)), a.shape)
                raise AssertionError(f"{n}{list(i)}: jax {a[i]!r}, wasm {b[i]!r} ({int((err > 1).sum())} of {err.size} outside tolerance)")
            worst = max(worst, e)
        elif not np.array_equal(a, b):
            i = np.unravel_index(int(np.argmax(a != b)), a.shape)
            raise AssertionError(f"{n}{list(i)}: jax {a[i]}, wasm {b[i]} ({int((a != b).sum())} of {a.size} differ)")
    return worst, ms
