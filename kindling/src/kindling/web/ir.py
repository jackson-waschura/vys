"""jaxpr -> a small array IR: calls inlined, random keys turned into plain uint32 pairs, constants folded, duplicates merged.

A `Body` is a straight list of `Node`s over `Val`s. Control flow nodes hold more bodies. Operands of elementwise nodes
broadcast the way lax lets them: rank 0, or same rank with ones.
"""
import collections
import functools
import numpy as np
import jax
import jax.numpy as jnp
from jax._src import core as jcore
from jax._src import source_info_util
from jax._src.random import prng

MAX_TABLE = 1 << 17
MAX_FOLD = 1 << 14          # elements; larger constant expressions are computed at run time


class Unsupported(Exception):
    """Raised once per build with every primitive the compiler does not know."""


class Val:
    __slots__ = ("shape", "dtype", "node", "const", "n", "tag")
    count = 0

    def __init__(self, shape, dtype, node=None, const=None):
        self.shape, self.dtype, self.node, self.const = tuple(int(s) for s in shape), np.dtype(dtype), node, const
        Val.count += 1
        self.n = Val.count

    @property
    def size(self):
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def splat(self):
        """The one value of a uniform constant, else None."""
        return self.const if self.const is not None and self.const.ndim == 0 else None

    def array(self):
        return np.broadcast_to(self.const, self.shape)

    def __repr__(self):
        return f"v{self.n}:{self.dtype}{list(self.shape)}"


class Node:
    __slots__ = ("op", "ins", "outs", "p", "bodies", "src")

    def __init__(self, op, ins, p, bodies=(), src=""):
        self.op, self.ins, self.p, self.bodies, self.src, self.outs = op, list(ins), p, list(bodies), src, []


class Body:
    def __init__(self, ins=()):
        self.ins, self.outs, self.nodes = list(ins), [], []


def constant(x, shape=None, dtype=None):
    x = np.asarray(x, dtype)
    shape = x.shape if shape is None else tuple(shape)
    if x.ndim and x.size and x.size < 1 << 22:
        f = x.reshape(-1)[0]
        same = x.view(np.uint8).reshape(-1, x.itemsize) if x.flags.c_contiguous else None
        if (same is not None and (same == same[0]).all()) or (same is None and (x == f).all()):
            x = np.asarray(f)
    v = Val(shape, x.dtype)
    v.const = x if x.ndim else np.asarray(x)
    return v


# ---- constant folding ----------------------------------------------------------------------------------------------

def _idiv(a, b):
    a, b = np.broadcast_arrays(a, b)
    if a.dtype.kind == "f":
        return a / b
    q = np.where(b == 0, 1, b)
    r = (np.abs(a.astype(np.int64)) // np.abs(q.astype(np.int64))) * np.sign(a.astype(np.int64)) * np.sign(q.astype(np.int64))
    return np.where(b == 0, -1, r).astype(a.dtype)


def _rem(a, b):
    if a.dtype.kind == "f":
        return np.fmod(a, b)
    a, b = np.broadcast_arrays(a, b)
    q = np.where(b == 0, 1, b)
    r = np.fmod(a.astype(np.int64), q.astype(np.int64))
    return np.where(b == 0, a, r).astype(a.dtype)


def _conv(x, t):
    if t == np.bool_:
        return x != 0
    if x.dtype.kind == "f" and t.kind in "iu":
        lo, hi = np.iinfo(t).min, np.iinfo(t).max
        return np.clip(np.nan_to_num(x.astype(np.float64), nan=0., posinf=hi, neginf=lo), lo, hi).astype(t)
    return x.astype(t)


def _sh(f):
    def g(a, b):
        n = a.dtype.itemsize * 8
        big = (b.astype(np.int64) < 0) | (b.astype(np.int64) >= n)
        return f(a, np.where(big, 0, b).astype(a.dtype), big, n)
    return g


FOLD = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": _idiv, "rem": _rem, "max": np.maximum, "min": np.minimum,
    "neg": np.negative, "abs": np.abs, "sign": np.sign, "not": np.invert, "and": np.bitwise_and, "or": np.bitwise_or,
    "xor": np.bitwise_xor, "eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal, "gt": np.greater,
    "ge": np.greater_equal, "sqrt": np.sqrt, "exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos, "square": np.square,
    "floor": np.floor, "ceil": np.ceil, "is_finite": np.isfinite, "pow": np.power,
    "shift_left": _sh(lambda a, b, big, n: np.where(big, 0, a << b).astype(a.dtype)),
    "shift_right_arithmetic": _sh(lambda a, b, big, n: np.where(big, a >> (n - 1), a >> b).astype(a.dtype)),
    "shift_right_logical": _sh(lambda a, b, big, n: np.where(big, 0, a.view(f"u{a.itemsize}") >> b.astype(f"u{a.itemsize}")).astype(a.dtype)),
    "clamp": lambda lo, x, hi: np.minimum(np.maximum(x, lo), hi),
}

ELEMENTWISE = set(FOLD) | {
    "round", "exp2", "log2", "expm1", "log1p", "tan", "tanh", "logistic", "asin", "acos", "atan", "atan2", "sinh", "cosh",
    "asinh", "acosh", "atanh", "rsqrt", "cbrt", "integer_pow", "population_count", "clz", "select", "convert", "bitcast",
    "polynomial", "fmuladd", "nextafter", "one_minus_square", "threefry2x32", "erf", "lt_to", "le_to", "eq_to"}
SAME = {"copy", "stop_gradient", "optimization_barrier", "copy_p", "random_wrap", "random_unwrap", "pvary", "dce_sink"}
CALLS = {"jit": "jaxpr", "pjit": "jaxpr", "custom_jvp_call": "call_jaxpr", "custom_vjp_call": "call_jaxpr",
         "closed_call": "call_jaxpr", "core_call": "call_jaxpr", "remat": "jaxpr", "checkpoint": "jaxpr", "remat2": "jaxpr",
         "custom_vjp_call_jaxpr": "fun_jaxpr", "composite": "jaxpr", "xla_call": "call_jaxpr"}
KEY_OPS = {"random_seed", "random_split", "random_fold_in", "random_bits", "raw_bits"}
DROP = {"sharding", "out_sharding", "indices_are_sorted", "unique_indices", "update_consts", "dimensions_", "weak_type",
        "accuracy", "unroll", "ft_in", "ft_out"}


def is_key(aval):
    return jnp.issubdtype(aval.dtype, jax.dtypes.prng_key)


def raw(aval):
    """shape, dtype of an abstract value with keys as uint32 pairs."""
    return ((*aval.shape, 2), np.dtype(np.uint32)) if is_key(aval) else (aval.shape, np.dtype(aval.dtype))


def _open(j):
    """jaxpr, consts of a Jaxpr or ClosedJaxpr (or a thunk of one)."""
    if hasattr(j, "eqns") and not hasattr(j, "jaxpr"):
        return j, []
    return j.jaxpr, list(j.consts)


def _joined(v, depth=0):
    """Is v a rearrangement of something concatenated?"""
    n = v.node
    if n is None or depth > 6 or n.op not in ("concat", "reshape", "slice", "transpose", "rev"):
        return False
    return n.op == "concat" or _joined(n.ins[0], depth + 1)


def origin(v, depth=0):
    """If v only rearranges elements of one other value: (that value, flat index into it for each element of v)."""
    n = v.node
    if v.const is not None or depth > 12:
        return None
    me = v, np.arange(v.size).reshape(v.shape)
    if n is None:
        return me
    if n.op == "concat":
        a = [origin(i, depth + 1) for i in n.ins]
        if any(x is None or x[0] is not a[0][0] for x in a):
            return me
        return a[0][0], np.concatenate([x[1] for x in a], n.p["dim"])
    if n.op not in ("reshape", "slice", "transpose", "rev", "broadcast", "gather") or n.op == "gather" and (n.ins[1].const is None or n.p["fill"]):
        return me
    o = origin(n.ins[0], depth + 1)
    if o is None or max(o[1].size, v.size) > MAX_TABLE:
        return me
    s, a = o
    if n.op == "reshape":
        return s, a.reshape(v.shape)
    if n.op == "slice":
        return s, a[tuple(slice(b, b + (m - 1) * t + 1, t) for b, m, t in zip(n.p["start"], v.shape, n.p["step"]))]
    if n.op == "transpose":
        return s, a.transpose(n.p["perm"])
    if n.op == "rev":
        return s, np.flip(a, n.p["dims"])
    if n.op == "broadcast":
        sh = [1] * len(v.shape)
        for k, d in enumerate(n.p["dims"]):
            sh[d] = a.shape[k]
        return s, np.broadcast_to(a.reshape(sh), v.shape)
    p, idx = n.p, n.ins[1].array()
    grid = np.meshgrid(*[np.arange(k) for k in v.shape], indexing="ij") if v.shape else []
    batch = [grid[d] for d in range(len(v.shape)) if d not in p["offset"]]
    window = [d for d in range(len(a.shape)) if d not in p["collapsed"] and d not in p["obatch"]]
    at = [np.zeros(v.shape, np.int64) for _ in a.shape]
    for k, m in enumerate(p["map"]):
        at[m] = at[m] + np.clip(idx[(*batch, k)], 0, a.shape[m] - p["sizes"][m])
    for d, q in zip(window, p["offset"]):
        at[d] = at[d] + grid[q]
    for d, k in zip(p["obatch"], p["ibatch"]):
        at[d] = batch[k]
    return s, a[tuple(at)]


def place(info):
    """Where a primitive was written, for the comments of the C source: the package's file it entered by, and the innermost line."""
    fs = [f"{f.file_name.split('kindling/')[-1]}:{f.start_line}" for f in source_info_util.user_frames(info.traceback) if "src/kindling/" in f.file_name]
    fs = [f for f in fs if not f.startswith(("web/", "world/"))]
    return f"{fs[-1]} {fs[0]}" if fs else ""


class Reader:
    """Turns one closed jaxpr into a Body. `missing` collects unsupported primitives over the whole build."""

    def __init__(self):
        self.missing = collections.Counter()
        self.traced = {}

    def body(self, jaxpr, consts, bind=None):
        """Body of a jaxpr. bind: {input index: Val} for inputs known to be constants."""
        b = _Scope(self)
        ins = []
        for k, v in enumerate(jaxpr.invars):
            val = bind.get(k) if bind else None
            ins.append(val if val is not None else Val(*raw(v.aval)))
        b.body.ins = ins
        b.body.outs = b.inline(jaxpr, consts, ins)
        prune(b.body)
        return b.body


class _Scope:
    def __init__(self, rd):
        self.rd, self.body, self.seen, self.where = rd, Body(), {}, ""

    # -- building -----------------------------------------------------------------------------------------------------
    def emit(self, op, ins, outs, p=None, bodies=()):
        """outs: [(shape, dtype)]. Returns Vals; the same node twice is one node."""
        p = p or {}
        key = None
        if not bodies:
            key = (op, tuple(self._k(v) for v in ins), repr(sorted(p.items(), key=lambda x: x[0])), tuple(map(str, outs)))
            if key in self.seen:
                return self.seen[key]
        n = Node(op, ins, p, bodies, self.where)
        n.outs = [Val(s, d, n) for s, d in outs]
        self.body.nodes.append(n)
        if key:
            self.seen[key] = n.outs
        return n.outs

    @staticmethod
    def _k(v):
        return ("c", v.shape, str(v.dtype), v.const.tobytes()) if v.splat is not None else v.n

    def one(self, op, ins, shape, dtype, p=None):
        p = p or {}
        dtype = np.dtype(dtype)
        size = int(np.prod(shape, dtype=np.int64))
        if op in ("broadcast",) and ins[0].splat is not None:
            return constant(ins[0].const, shape)
        if op in FOLD and all(v.const is not None for v in ins) and (size <= MAX_FOLD or all(v.splat is not None for v in ins)):
            with np.errstate(all="ignore"):
                a = [v.const if v.const.ndim or all(x.splat is not None for x in ins) else np.broadcast_to(v.const, v.shape) for v in ins]
                if op == "pow":
                    r = np.power(a[0].astype(np.float64), a[1].astype(np.float64))
                else:
                    r = FOLD[op](*a)
            r = np.asarray(r).astype(dtype)
            return constant(r if r.ndim == 0 else np.broadcast_to(r, shape).copy(), shape)
        if op == "convert":
            v = ins[0]
            if v.dtype == dtype:
                return v
            if v.const is not None and size <= MAX_FOLD or v.splat is not None:
                return constant(_conv(v.const, dtype), shape)
        if op == "bitcast" and ins[0].const is not None:
            return constant(np.frombuffer(ins[0].const.tobytes(), dtype).reshape(ins[0].const.shape), shape)
        if op == "select" and ins[0].splat is not None:
            v = ins[1 if ins[0].splat else 2]
            return self.broadcast_to(v, shape)
        if op in ("mul", "div") and ins[1].splat is not None and ins[1].splat == 1 and ins[0].shape == tuple(shape):
            return ins[0]
        if op == "mul" and ins[0].splat is not None and ins[0].splat == 1 and ins[1].shape == tuple(shape):
            return ins[1]
        if op in ("add", "sub") and dtype.kind != "f" and ins[1].splat is not None and ins[1].splat == 0 and ins[0].shape == tuple(shape):
            return ins[0]
        return self.emit(op, ins, [(shape, dtype)], p)[0]

    # -- index-only operations ----------------------------------------------------------------------------------------
    def broadcast_to(self, v, shape):
        """Trailing-aligned broadcast."""
        shape = tuple(shape)
        if v.shape == shape:
            return v
        return self.broadcast(v, shape, tuple(range(len(shape) - len(v.shape), len(shape))))

    def broadcast(self, v, shape, dims):
        if v.splat is not None:
            return constant(v.const, shape)
        if v.shape == tuple(shape) and tuple(dims) == tuple(range(len(shape))):
            return v
        if v.const is not None and list(dims) == sorted(dims):
            sh = [1] * len(shape)
            for k, d in enumerate(dims):
                sh[d] = v.shape[k]
            n = int(np.prod(shape))
            if n == v.size:
                return constant(v.const.reshape(shape), shape)
            if n <= 1024:
                return constant(np.broadcast_to(v.const.reshape(sh), shape).copy(), shape)
        return self.one("broadcast", [v], shape, v.dtype, dict(dims=tuple(int(d) for d in dims)))

    def reshape(self, v, shape):
        shape = tuple(int(s) for s in shape)
        if v.shape == shape:
            return v
        if v.const is not None:
            return constant(v.const.reshape(shape) if v.const.ndim else v.const, shape)
        if v.node is not None and v.node.op == "reshape":
            return self.reshape(v.node.ins[0], shape)
        if v.node is not None and v.node.op == "gather" and not v.node.p["offset"] and v.node.ins[1].const is not None and not v.node.p["obatch"]:
            n = v.node
            return self.one("gather", [n.ins[0], self.reshape(n.ins[1], (*shape, n.ins[1].shape[-1]))], shape, v.dtype, n.p)
        return self.one("reshape", [v], shape, v.dtype)

    def slice(self, v, start, stop, step):
        start, stop, step = [tuple(int(x) for x in t) for t in (start, stop, step)]
        shape = tuple(max(0, -(-(b - a) // c)) for a, b, c in zip(start, stop, step))
        if shape == v.shape and all(c == 1 for c in step):
            return v
        if v.const is not None:
            if v.const.ndim == 0:
                return constant(v.const, shape)
            if int(np.prod(shape)) <= MAX_FOLD:
                return constant(v.const[tuple(slice(a, b, c) for a, b, c in zip(start, stop, step))].copy(), shape)
        n = v.node
        if n is not None and n.op == "concat":                     # a slice that stays inside one part
            d, at = n.p["dim"], 0
            for part in n.ins:
                m = part.shape[d]
                if start[d] >= at and stop[d] <= at + m and stop[d] > start[d]:
                    s, e = list(start), list(stop)
                    s[d], e[d] = s[d] - at, e[d] - at
                    return self.slice(part, s, e, step)
                at += m
        if n is not None and n.op == "slice":
            s0, t0 = n.p["start"], n.p["step"]
            s = tuple(a + b * t for a, b, t in zip(s0, start, t0))
            t = tuple(a * b for a, b in zip(t0, step))
            e = tuple(a + (m - 1) * c + 1 if m else a for a, m, c in zip(s, shape, t))
            return self.slice(n.ins[0], s, e, t)
        return self.one("slice", [v], shape, v.dtype, dict(start=start, step=step))

    def transpose(self, v, perm):
        perm = tuple(int(p) for p in perm)
        shape = tuple(v.shape[p] for p in perm)
        if perm == tuple(range(len(perm))):
            return v
        if v.const is not None and (v.const.ndim == 0 or v.size <= MAX_FOLD):
            return constant(v.const.transpose(perm).copy() if v.const.ndim else v.const, shape)
        return self.one("transpose", [v], shape, v.dtype, dict(perm=perm))

    def concat(self, vs, dim):
        vs = [v for v in vs if v.shape[dim]]
        if len(vs) == 1:
            return vs[0]
        shape = list(vs[0].shape)
        shape[dim] = sum(v.shape[dim] for v in vs)
        if all(v.const is not None for v in vs):
            return constant(np.concatenate([v.array() for v in vs], dim))
        size = int(np.prod(shape))
        if size <= MAX_TABLE and any(_joined(v) for v in vs):       # copies of copies of one array: look it up in one go
            src = [origin(v) for v in vs]
            if all(s is not None and s[0] is src[0][0] for s in src):
                table = np.concatenate([s[1] for s in src], dim).astype(np.int32)
                flat = self.reshape(src[0][0], (src[0][0].size,))
                return self.one("gather", [flat, constant(table[..., None])], shape, vs[0].dtype, dict(
                    offset=(), collapsed=(0,), map=(0,), obatch=(), ibatch=(), sizes=(1,), fill=None))
        return self.one("concat", vs, shape, vs[0].dtype, dict(dim=int(dim)))

    def squeeze(self, v, dims):
        dims = {d % len(v.shape) for d in dims}
        return self.reshape(v, [s for i, s in enumerate(v.shape) if i not in dims])

    # -- reading ------------------------------------------------------------------------------------------------------
    def trace(self, f, vals, key=None):
        """Inline a Python function of raw arrays, by tracing it."""
        avals = [jax.ShapeDtypeStruct(v.shape, v.dtype) for v in vals]
        k = (key, tuple((v.shape, str(v.dtype)) for v in vals)) if key else None
        j = self.rd.traced.get(k) if k else None
        if j is None:
            j = jax.make_jaxpr(f)(*avals)
            if k:
                self.rd.traced[k] = j
        return self.inline(j.jaxpr, j.consts, vals)

    def inline(self, jaxpr, consts, ins):
        env = {}
        for v, c in zip(jaxpr.constvars, consts):
            env[v] = c if isinstance(c, Val) else constant(np.asarray(jax.random.key_data(c) if is_key(v.aval) else c))
            env[v].shape = raw(v.aval)[0]
        assert len(jaxpr.invars) == len(ins)
        env.update(zip(jaxpr.invars, ins))

        def read(a):
            if hasattr(a, "val"):
                x = a.val
                if is_key(a.aval):
                    x = jax.random.key_data(x)
                s, d = raw(a.aval)
                return constant(np.broadcast_to(np.asarray(x), s).astype(d), s)
            return env[a]
        for e in jaxpr.eqns:
            if all(type(v).__name__ == "DropVar" for v in e.outvars) and e.outvars:
                continue
            outs = self.eqn(e, [read(a) for a in e.invars])
            for v, x in zip(e.outvars, outs):
                env[v] = x
        return [read(a) for a in jaxpr.outvars]

    def eqn(self, e, x):
        name, p = e.primitive.name, e.params
        if name in CALLS:
            j = p.get(CALLS[name])
            j = j if j is not None else p.get("call_jaxpr", p.get("jaxpr"))
            if callable(j) and not hasattr(j, "eqns") and not hasattr(j, "jaxpr"):
                j = j()
            jx, cs = _open(j)
            nc = len(x) - len(jx.invars)
            return self.inline(jx, cs, x[nc:] if nc > 0 else x)
        f = getattr(self, "op_" + name.replace("-", "_"), None)
        out = [raw(v.aval) for v in e.outvars]
        keyed = any(is_key(a.aval) for a in (*e.invars, *e.outvars))
        if name in SAME:
            return x
        self.where = place(e.source_info)
        if name in KEY_OPS:
            return self.keys(e, x)
        if keyed and name not in ("cond", "while", "scan"):
            # an ordinary operation on keys: do it to both halves
            def both(*a):
                r = jax.vmap(lambda *b: tuple(e.primitive.bind(*b, **p)) if e.primitive.multiple_results else
                             e.primitive.bind(*b, **p), in_axes=[-1 if is_key(i.aval) else None for i in e.invars], out_axes=-1)(*a)
                return r
            return self.trace(both, x)
        if name in ELEMENTWISE and f is None:
            q = {k: v for k, v in p.items() if k not in DROP}
            if len(out) == 1:
                return [self.one(name, x, *out[0], q)]
            return self.emit(name, x, out, q)
        if f is None:
            self.rd.missing[name] += 1
            return [constant(np.zeros((), d), sh) for sh, d in out]
        r = f(x, p, out, e)
        return r if isinstance(r, list) else [r]

    # keys ---------------------------------------------------------------------------------------------------------------
    def keys(self, e, x):
        name, p = e.primitive.name, e.params
        kt = next(a.aval for a in (*e.invars, *e.outvars) if is_key(a.aval))
        impl, nd = kt.dtype._impl, len(kt.shape)
        sig = (name, repr({k: v for k, v in p.items() if k not in DROP and k != "impl"}), impl.name, str(kt.shape))
        if name == "random_seed":
            f = lambda s: prng.random_seed_impl_base(s, impl=impl)
        elif name == "random_split":
            f = lambda k: prng.random_split_impl_base(impl, k, nd, shape=p["shape"])
        elif name == "random_fold_in":
            f = lambda k, m: prng.random_fold_in_impl_base(impl, k, m, kt.shape)
        elif name == "random_bits":
            f = lambda k: prng.random_bits_impl_base(impl, k, nd, bit_width=p["bit_width"], shape=p["shape"],
                                                     num_streams=p.get("num_streams", 1), order=p.get("order"))
        else:
            f = lambda k: prng.raw_bits_impl_base(impl, k, nd, shape=p["shape"])
        return self.trace(f, x, sig)

    def op_iota_2x32_shape(self, x, p, out, e):
        sh = tuple(p["shape"])
        n = int(np.prod(sh))
        assert n < 2 ** 32
        return [constant(np.uint32(0), sh), self.reshape(self.one("iota", [], (n,), np.uint32, dict(dim=0)), sh)]

    def op_call_hi_primitive(self, x, p, out, e):
        prim = p["_prim"]

        def f(*a):
            r = prim.expand(*jax.tree.unflatten(prim.in_tree, a))
            return jax.tree.leaves(r)
        return self.trace(f, x)

    # elementwise that need a word ---------------------------------------------------------------------------------------
    def op_convert_element_type(self, x, p, out, e):
        return self.one("convert", x, *out[0])

    def op_bitcast_convert_type(self, x, p, out, e):
        if x[0].dtype.itemsize != out[0][1].itemsize:
            self.rd.missing["bitcast_convert_type between sizes"] += 1
        return self.one("bitcast", x, *out[0])

    def op_select_n(self, x, p, out, e):
        if len(x) != 3 or x[0].dtype != np.bool_:
            c = x[1]
            for k in range(2, len(x)):
                w = self.one("eq", [x[0], constant(np.asarray(k - 1, x[0].dtype))], x[0].shape, np.bool_)
                c = self.one("select", [w, x[k], c], *out[0])
            return c
        return self.one("select", [x[0], x[2], x[1]], *out[0])       # lax lists the False case first

    def op_erf_inv(self, x, p, out, e):
        from jax._src.lax import special
        return self.trace(special.erf_inv_impl, x, "erf_inv")

    def op_erfc(self, x, p, out, e):
        from jax._src.lax import erf
        return self.trace(erf.erfc_impl, x, "erfc")

    def op_add_any(self, x, p, out, e):
        return self.one("add", x, *out[0])
    op_add_jaxvals = op_add_any

    def op_platform_index(self, x, p, out, e):
        i = next((i for i, ps in enumerate(p["platforms"]) if ps and "cpu" in ps), None)
        return constant(np.int32(i if i is not None else list(p["platforms"]).index(None)))

    def op_empty(self, x, p, out, e):
        return constant(np.zeros((), out[0][1]), out[0][0])
    op_empty2 = op_empty

    def op_tie(self, x, p, out, e):
        return x[1]

    # shapes -------------------------------------------------------------------------------------------------------------
    def op_broadcast_in_dim(self, x, p, out, e):
        d = p.get("broadcast_dimensions")
        sh = out[0][0]
        if d is None:
            d = tuple(range(len(sh) - len(x[0].shape), len(sh)))
        return self.broadcast(x[0], sh, d)

    def op_reshape(self, x, p, out, e):
        v = x[0]
        if p.get("dimensions") is not None and tuple(p["dimensions"]) != tuple(range(len(v.shape))):
            v = self.transpose(v, p["dimensions"])
        return self.reshape(v, out[0][0])

    def op_squeeze(self, x, p, out, e):
        return self.reshape(x[0], out[0][0])
    op_expand_dims = op_squeeze

    def op_transpose(self, x, p, out, e):
        return self.transpose(x[0], p["permutation"])

    def op_rev(self, x, p, out, e):
        if x[0].const is not None and (x[0].const.ndim == 0 or x[0].size <= MAX_FOLD):
            return constant(np.flip(x[0].const, p["dimensions"]).copy() if x[0].const.ndim else x[0].const, x[0].shape)
        return self.one("rev", x, *out[0], dict(dims=tuple(p["dimensions"])))

    def op_slice(self, x, p, out, e):
        return self.slice(x[0], p["start_indices"], p["limit_indices"], p["strides"] or (1,) * len(x[0].shape))

    def op_iota(self, x, p, out, e):
        d = p["dimension"]
        sh, t = out[0]
        if sh[d] == 1:
            return constant(np.zeros((), t), sh)
        return self.one("iota", [], sh, t, dict(dim=d))

    def op_concatenate(self, x, p, out, e):
        return self.concat(x, p["dimension"])

    def op_stack(self, x, p, out, e):
        a = p["axis"] % len(out[0][0])
        return self.concat([self.reshape(v, (*v.shape[:a], 1, *v.shape[a:])) for v in x], a)

    def op_unstack(self, x, p, out, e):
        v = x[0]
        a = p["axis"] % len(v.shape)
        r = []
        for k in range(v.shape[a]):
            lo, hi = [0] * len(v.shape), list(v.shape)
            lo[a], hi[a] = k, k + 1
            r.append(self.squeeze(self.slice(v, lo, hi, (1,) * len(v.shape)), (a,)))
        return r

    def op_split(self, x, p, out, e):
        v, a, at, r = x[0], p["axis"], 0, []
        for m in p["sizes"]:
            lo, hi = [0] * len(v.shape), list(v.shape)
            lo[a], hi[a] = at, at + m
            r.append(self.slice(v, lo, hi, (1,) * len(v.shape)))
            at += m
        return r

    def op_tile(self, x, p, out, e):
        v = x[0]
        reps = p["reps"]
        v = self.reshape(v, (1,) * (len(reps) - len(v.shape)) + v.shape)
        for d, r in enumerate(reps):
            if v.shape[d] == 1:
                v = self.broadcast(v, (*v.shape[:d], r, *v.shape[d + 1:]), range(len(v.shape))) if r != 1 else v
            else:
                v = self.concat([v] * r, d)
        return v

    def op_pad(self, x, p, out, e):
        v, fill = x
        cfg = [tuple(int(a) for a in c) for c in p["padding_config"]]
        lo = [max(0, -a) for a, _, _ in cfg]
        hi = [s - max(0, -b) for s, (_, b, _) in zip(v.shape, cfg)]
        if any(i and (a < 0 or b < 0) for a, b, i in cfg):
            self.rd.missing["pad: negative with interior"] += 1
        v = self.slice(v, lo, hi, (1,) * len(lo))
        cfg = tuple((max(a, 0), max(b, 0), i) for a, b, i in cfg)
        if all(c == (0, 0, 0) for c in cfg):
            return v
        if all(i == 0 for _, _, i in cfg):
            for d, (a, b, _) in enumerate(cfg):
                side = lambda n: [constant(fill.const, (*v.shape[:d], n, *v.shape[d + 1:])) if fill.const is not None else
                                  self.broadcast(fill, (*v.shape[:d], n, *v.shape[d + 1:]), ())] if n else []
                v = self.concat([*side(a), v, *side(b)], d)
            return v
        return self.one("pad", [v, fill], *out[0], dict(cfg=cfg))

    # indexing -----------------------------------------------------------------------------------------------------------
    def op_gather(self, x, p, out, e):
        d = p["dimension_numbers"]
        mode = str(p["mode"]).split(".")[-1]
        v = x[0]
        fill = p.get("fill_value")
        if fill is None:
            t = v.dtype
            fill = np.nan if t.kind == "f" else True if t == np.bool_ else np.iinfo(t).min if t.kind == "i" else np.iinfo(t).max
        q = dict(offset=tuple(d.offset_dims), collapsed=tuple(d.collapsed_slice_dims), map=tuple(d.start_index_map),
                 obatch=tuple(d.operand_batching_dims), ibatch=tuple(d.start_indices_batching_dims),
                 sizes=tuple(int(s) for s in p["slice_sizes"]), fill=repr(np.asarray(fill, v.dtype).item()) if "FILL" in mode else None)
        i = x[1].const
        if q["fill"] is not None and i is not None and i.size and all(
                (k >= 0).all() and (k <= v.shape[m] - q["sizes"][m]).all() for m, k in zip(q["map"], np.moveaxis(x[1].array(), -1, 0))):
            q["fill"] = None                                       # every look-up is known to be inside
        return self.one("gather", [v, x[1]], *out[0], q)

    def op_dynamic_slice(self, x, p, out, e):
        v, starts, sizes = x[0], x[1:], p["slice_sizes"]
        if all(s.const is not None for s in starts):
            lo = [int(np.clip(int(s.const), 0, n - m)) for s, n, m in zip(starts, v.shape, sizes)]
            return self.slice(v, lo, [a + m for a, m in zip(lo, sizes)], (1,) * len(lo))
        return self.one("dslice", x, *out[0], dict())

    def op_dynamic_update_slice(self, x, p, out, e):
        if x[1].shape == x[0].shape:
            return x[1]
        return self.one("dus", x, *out[0], dict())

    def _scatter(kind):
        def f(self, x, p, out, e):
            d = p["dimension_numbers"]
            mode = str(p["mode"]).split(".")[-1]
            return self.one("scatter", x, *out[0], dict(
                kind=kind, window=tuple(d.update_window_dims), inserted=tuple(d.inserted_window_dims),
                map=tuple(d.scatter_dims_to_operand_dims), obatch=tuple(d.operand_batching_dims),
                ibatch=tuple(d.scatter_indices_batching_dims), clip="CLIP" in mode))
        return f
    op_scatter, op_scatter_add, op_scatter_sub, op_scatter_mul, op_scatter_min, op_scatter_max = \
        map(_scatter, ("set", "add", "sub", "mul", "min", "max"))

    # reductions ---------------------------------------------------------------------------------------------------------
    def _reduce(kind):
        def f(self, x, p, out, e):
            axes = tuple(sorted(a for a in p["axes"]))
            v = x[0]
            if all(v.shape[a] == 1 for a in axes):
                return self.reshape(v, out[0][0])
            if v.splat is not None and kind in ("max", "min", "or", "and"):
                return constant(v.const, out[0][0])
            return self.one("reduce", x, *out[0], dict(kind=kind, axes=axes))
        return f
    op_reduce_sum, op_reduce_prod, op_reduce_max, op_reduce_min, op_reduce_or, op_reduce_and, op_reduce_xor = \
        map(_reduce, ("add", "mul", "max", "min", "or", "and", "xor"))

    def op_reduce(self, x, p, out, e):
        # only the monoids lax itself would have recognised
        j, _ = _open(p["jaxpr"]) if "jaxpr" in p else (None, 0)
        if j is not None and len(j.eqns) == 1 and len(x) == 2:
            k = {"add": "add", "mul": "mul", "max": "max", "min": "min", "or": "or", "and": "and"}.get(j.eqns[0].primitive.name)
            if k:
                r = self.one("reduce", x[:1], *out[0], dict(kind=k, axes=tuple(sorted(p["dimensions"]))))
                return self.one(k, [r, x[1]], *out[0])
        self.rd.missing["reduce (general)"] += 1
        return constant(np.zeros((), out[0][1]), out[0][0])

    def op_argmax(self, x, p, out, e, kind="max"):
        a, = p["axes"]
        return self.one("argbest", x, *out[0], dict(kind=kind, axis=a))

    def op_argmin(self, x, p, out, e):
        return self.op_argmax(x, p, out, e, "min")

    def _cum(kind):
        def f(self, x, p, out, e):
            return self.one("cum", x, *out[0], dict(kind=kind, axis=p["axis"], reverse=bool(p["reverse"])))
        return f
    op_cumsum, op_cumprod, op_cummax, op_cummin = map(_cum, ("add", "mul", "max", "min"))

    def _window(kind):
        def f(self, x, p, out, e):
            if any(d != 1 for d in (*p["base_dilation"], *p["window_dilation"])):
                self.rd.missing["reduce_window with dilation"] += 1
            return self.one("window", x[:1], *out[0], dict(kind=kind, size=tuple(p["window_dimensions"]), stride=tuple(p["window_strides"]),
                                                           lo=tuple(int(a) for a, _ in p["padding"])))
        return f
    op_reduce_window_sum, op_reduce_window_max, op_reduce_window_min = map(_window, ("add", "max", "min"))

    def op_dot_general(self, x, p, out, e):
        (lc, rc), (lb, rb) = p["dimension_numbers"]
        a, b = x
        t = out[0][1]
        a, b = (self.one("convert", [v], v.shape, t) for v in (a, b))
        return self.one("dot", [a, b], *out[0], dict(lc=tuple(lc), rc=tuple(rc), lb=tuple(lb), rb=tuple(rb)))

    def op_sort(self, x, p, out, e):
        return self.emit("sort", x, out, dict(dim=int(p["dimension"]), keys=int(p["num_keys"])))

    def op_top_k(self, x, p, out, e):
        return self.emit("top_k", x, out, dict(k=int(p["k"]), dim=int(p.get("axis", len(x[0].shape) - 1)) % len(x[0].shape)))

    # control flow -------------------------------------------------------------------------------------------------------
    def op_cond(self, x, p, out, e):
        i, args, br = x[0], x[1:], p["branches"]
        if i.const is not None:
            j, c = _open(br[int(np.clip(int(i.const), 0, len(br) - 1))])
            return self.inline(j, c, args)
        bind = {k: v for k, v in enumerate(args) if v.const is not None}
        bodies = [self.rd.body(*_open(b), bind) for b in br]
        # an argument no branch reads need not be passed
        return self.emit("cond", [i, *args], out, {}, bodies)

    def op_while(self, x, p, out, e):
        nc, nb = p["cond_nconsts"], p["body_nconsts"]
        cc, bc, init = x[:nc], x[nc:nc + nb], x[nc + nb:]
        cj, bj = _open(p["cond_jaxpr"]), _open(p["body_jaxpr"])
        if cj[0].outvars[0].aval.shape:              # vmap leaves one flag per row: go on while any is set, hold the others
            cj, bj, cc, bc, nc, nb = self._batched_while(cj, bj, cc, bc)
            x = [*cc, *bc, *init]
        fixed = {}
        while True:
            body = self.rd.body(*bj, {**{k: v for k, v in enumerate(bc) if v.const is not None}, **{nb + k: v for k, v in fixed.items()}})
            more = {k: init[k] for k in range(len(init)) if k not in fixed and init[k].const is not None and body.outs[k] is body.ins[nb + k]}
            if not more:
                break
            fixed.update(more)
        cond = self.rd.body(*cj, {**{k: v for k, v in enumerate(cc) if v.const is not None}, **{nc + k: v for k, v in fixed.items()}})
        return self.emit("while", x, out, dict(nc=nc, nb=nb), [cond, body])

    def _batched_while(self, cj, bj, cc, bc):
        nc, nb = len(cc), len(bc)
        st = lambda vs: [jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in vs]
        ev = lambda j, a: jcore.eval_jaxpr(j[0], j[1], *a)

        def go(*a):
            return jnp.any(ev(cj, a)[0])

        def body(*a):
            c, b, carry = a[:nc], a[nc:nc + nb], a[nc + nb:]
            on = ev(cj, (*c, *carry))[0]
            pick = lambda new, old: jnp.where(on.reshape(on.shape + (1,) * (new.ndim - on.ndim)), new, old)
            return [pick(n, o) for n, o in zip(ev(bj, (*b, *carry)), carry)]
        ci, bi = cj[0].invars, bj[0].invars
        g, h = jax.make_jaxpr(go)(*st(ci)), jax.make_jaxpr(body)(*st(ci[:nc]), *st(bi))
        return _open(g), _open(h), cc, [*cc, *bc], nc, nc + nb

    def op_scan(self, x, p, out, e):
        j = _open(p["jaxpr"])
        if "ft_in" in p:
            nc, nr, nx = (len(list(g)) for g in p["ft_in"].update(list(range(len(x)))).unpack())
        else:
            nc, nr = p["num_consts"], p["num_carry"]
            nx = len(x) - nc - nr
        assert nc + nr + nx == len(x), "scan operands"
        cs, init, xs = x[:nc], x[nc:nc + nr], x[nc + nr:]
        bind = {k: v for k, v in enumerate(cs) if v.const is not None}
        bind.update({nc + nr + k: constant(v.const, v.shape[1:]) for k, v in enumerate(xs) if v.splat is not None})
        while True:
            body = self.rd.body(*j, bind)
            more = {nc + k: init[k] for k in range(nr) if nc + k not in bind and init[k].const is not None and body.outs[k] is body.ins[nc + k]}
            if not more:
                break
            bind.update(more)
        n = p["length"]
        if n == 1:                             # no loop needed
            one = [self.reshape(v, v.shape[1:]) for v in xs]
            r = self.inline(*j, [*cs, *init, *one])
            return [*r[:nr], *(self.reshape(v, (1, *v.shape)) for v in r[nr:])]
        return self.emit("scan", x, out, dict(nc=nc, nr=nr, length=n, reverse=bool(p["reverse"])), [body])


def _needs(body, wanted):
    """Which inputs of a body the given results depend on."""
    live = {v.n for v in wanted}
    for n in reversed(body.nodes):
        if any(v.n in live for v in n.outs):
            live.update(v.n for v in n.ins)
    return [v.n in live for v in body.ins]


def _drop_outs(n, keep):
    """Remove results of a control flow node that nobody reads, and what a loop carries along only for them."""
    if n.op == "cond":
        for b in n.bodies:
            b.outs = [o for o, k in zip(b.outs, keep) if k]
            prune(b)
        n.outs = [o for o, k in zip(n.outs, keep) if k]
        return
    b, nc = n.bodies[-1], n.p["nc"]
    skip, before = (nc, nc) if n.op == "scan" else (n.p["nb"], nc + n.p["nb"])         # where the carry starts, in the body and in the node
    nr = n.p["nr"] if n.op == "scan" else len(b.outs)
    asked = [k for k in _needs(n.bodies[0], n.bodies[0].outs)[nc:]] if n.op == "while" else [False] * nr
    carry, ys = [a or k for a, k in zip(asked, keep)], keep[nr:]
    while True:
        need = _needs(b, [o for o, k in zip(b.outs, carry + ys) if k])[skip:skip + nr]
        more = [c or k for c, k in zip(carry, need)]
        if more == carry:
            break
        carry = more
    pick = lambda xs, at: [*xs[:at], *(x for x, k in zip(xs[at:at + nr], carry) if k), *xs[at + nr:]]
    b.outs = [o for o, k in zip(b.outs, carry + ys) if k]
    n.outs = [o for o, k in zip(n.outs, carry + ys) if k]
    b.ins, n.ins = pick(b.ins, skip), pick(n.ins, before)
    if n.op == "while":
        n.bodies[0].ins = pick(n.bodies[0].ins, nc)
    else:
        n.p["nr"] = sum(carry)
    prune(b)


def prune(body):
    """Drop nodes nobody uses."""
    live = {v.n for v in body.outs}
    keep = []
    for n in reversed(body.nodes):
        if any(v.n in live for v in n.outs):
            if n.bodies and not all(v.n in live for v in n.outs):
                _drop_outs(n, [v.n in live for v in n.outs])
            keep.append(n)
            live.update(v.n for v in n.ins)
    body.nodes = keep[::-1]


def read(fn, *args):
    """Body of fn(*args); args and results are flat lists of arrays or ShapeDtypeStructs (keys allowed)."""
    j = jax.make_jaxpr(fn)(*args)
    rd = Reader()
    b = rd.body(j.jaxpr, j.consts)
    if rd.missing:
        raise Unsupported("the web compiler does not know: " + ", ".join(f"{k} (x{n})" for k, n in sorted(rd.missing.items())))
    return b


def count(body):
    """Node counts by op, nested bodies included."""
    c = collections.Counter(n.op for n in body.nodes)
    for n in body.nodes:
        for b in n.bodies:
            c += count(b)
    return c
