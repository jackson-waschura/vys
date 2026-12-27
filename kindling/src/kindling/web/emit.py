"""Array IR -> C. One function per loop group, a static memory plan, no allocation at run time.

Memory: every stored value lives at a fixed offset of one block `M`, chosen from its lifetime. Values that replace
persistent state (or a loop's carry) are written straight over the old ones as soon as nobody reads those any more.
"""
import collections
import hashlib
import re
import numpy as np
from .plan import CONTROL, Plan, split_reshape

CT = {"float32": "float", "int32": "int32_t", "uint32": "uint32_t", "bool": "_Bool", "uint8": "uint8_t", "int8": "int8_t",
      "int16": "int16_t", "uint16": "uint16_t"}
MT = {**CT, "bool": "uint8_t"}


def lit(x, dtype):
    x = np.asarray(x).astype(dtype).item()
    if dtype == np.bool_:
        return "1" if x else "0"
    if dtype.kind == "f":
        if x != x:
            return "NAN"
        if x in (float("inf"), float("-inf")):
            return "INFINITY" if x > 0 else "(-INFINITY)"
        return f"({float(x).hex()}f)" if x < 0 or str(x)[0] == "-" else f"{float(x).hex()}f"
    if dtype == np.uint32:
        return f"{x}u"
    return "(-2147483647-1)" if x == -2 ** 31 else f"({x})" if x < 0 else str(x)


class Ix:
    """An index: constant plus integer multiples of loop variables and computed ints."""
    __slots__ = ("t", "c")

    def __init__(self, t=None, c=0):
        self.t, self.c = {k: v for k, v in (t or {}).items() if v}, int(c)

    def __add__(self, o):
        if isinstance(o, int):
            return Ix(self.t, self.c + o)
        t = dict(self.t)
        for k, v in o.t.items():
            t[k] = t.get(k, 0) + v
        return Ix(t, self.c + o.c)

    def __mul__(self, m):
        return Ix({k: v * m for k, v in self.t.items()}, self.c * m)

    def key(self):
        return (tuple(sorted(self.t.items())), self.c)

    def text(self):
        s = "+".join(k if v == 1 else f"{k}*{v}" for k, v in self.t.items())
        if self.c or not s:
            s = f"{s}+{self.c}" if s and self.c > 0 else f"{s}{self.c}" if s else str(self.c)
        return s


ZERO = Ix()

BIN = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^"}
CMP = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
UN = {k: k + "_" for k in ("exp", "log", "sin", "cos", "tan", "tanh", "logistic", "asin", "acos", "atan", "exp2", "log2", "expm1",
                           "log1p", "sinh", "cosh", "asinh", "acosh", "atanh", "cbrt", "erf")}


def combine(kind, a, b, t):
    """One step of a reduction, as an expression."""
    if t == np.bool_:
        return {"max": f"{a} | {b}", "or": f"{a} | {b}", "min": f"{a} & {b}", "and": f"{a} & {b}", "xor": f"{a} ^ {b}", "add": f"{a} | {b}"}[kind]
    if kind in ("max", "min"):
        if t.kind == "f":
            return f"f{kind}_({a}, {b})"
        return f"({a} {'>' if kind == 'max' else '<'} {b} ? {a} : {b})"
    return f"{a} {dict(add='+', mul='*', sub='-', **{'or': '|', 'and': '&', 'xor': '^'})[kind]} {b}"


def identity(kind, t):
    if t == np.bool_:
        return "1" if kind in ("min", "and") else "0"
    if kind in ("add", "or", "xor"):
        return lit(0, t)
    if kind == "mul":
        return lit(1, t)
    if kind == "and":
        return lit(-1, np.dtype(np.int32)) if t.kind == "i" else lit(np.iinfo(t).max, t)
    if t.kind == "f":
        return "(-INFINITY)" if kind == "max" else "INFINITY"
    return lit(np.iinfo(t).min if kind == "max" else np.iinfo(t).max, t)


def _int_range(v, depth=0):
    """Known bounds of an integer value, or None. Saves clamps in front of table look-ups."""
    if v.const is not None:
        return (int(v.const.min()), int(v.const.max())) if v.const.size and v.dtype.kind in "iub" else None
    n = v.node
    if v.dtype == np.bool_:
        return 0, 1
    if n is None or depth > 24 or v.dtype.kind not in "iu":
        return None
    r = lambda k: _int_range(n.ins[k], depth + 1)
    op = n.op
    if op == "iota":
        return 0, v.shape[n.p["dim"]] - 1
    if op in ("broadcast", "reshape", "slice", "transpose", "rev", "copy"):
        return r(0)
    if op == "dslice" or (op == "gather" and n.p["fill"] is None):
        return r(0)
    if op == "convert":
        a = r(0)
        return a if a and (v.dtype.kind == "i" or a[0] >= 0) and a[1] < 2 ** 31 else None
    if op == "concat":
        rs = [_int_range(i, depth + 1) for i in n.ins]
        return (min(a for a, _ in rs), max(b for _, b in rs)) if all(rs) else None
    if op in ("max", "min"):
        a, b = r(0), r(1)
        if a and b:
            f = max if op == "max" else min
            return f(a[0], b[0]), f(a[1], b[1])
        one = a or b
        big = 2 ** 31 - 1 if v.dtype.kind == "i" else 2 ** 32 - 1
        low = -2 ** 31 if v.dtype.kind == "i" else 0
        return None if one is None else (one[0], big) if op == "max" else (low, one[1])
    if op in ("add", "sub", "mul"):
        a, b = r(0), r(1)
        if not a or not b:
            return None
        if op == "add":
            c = a[0] + b[0], a[1] + b[1]
        elif op == "sub":
            c = a[0] - b[1], a[1] - b[0]
        else:
            q = [x * y for x in a for y in b]
            c = min(q), max(q)
        return c if c[0] >= -2 ** 31 and c[1] < 2 ** 31 else None
    if op == "select":
        w = n.ins[0].node
        if w is not None and w.op == "lt" and w.ins[1].splat is not None and w.ins[1].dtype.kind in "iu":
            q = _int_range(w.ins[0], depth + 1)
            if q and q[0] >= int(w.ins[1].const):
                return r(2)
        a, b = r(1), r(2)
        return (min(a[0], b[0]), max(a[1], b[1])) if a and b else None
    if op == "rem":
        a, b = r(0), r(1)
        if b and b[0] > 0 and a:
            return (0 if a[0] >= 0 else -b[1] + 1), b[1] - 1
    if op == "div":
        a, b = r(0), r(1)
        if a and b and b[0] > 0 and a[0] >= 0:
            return 0, a[1] // b[0]
    if op == "argbest":
        return 0, n.ins[0].shape[n.p["axis"]] - 1
    if op == "sort" or op == "top_k":
        k = [o.n for o in n.outs].index(v.n)
        return r(k) if op == "sort" else r(0) if k == 0 else (0, n.ins[0].shape[n.p["dim"]] - 1)
    if op == "shift_right_logical" and n.ins[1].splat is not None and v.dtype.kind == "u":
        return 0, (2 ** 32 - 1) >> min(31, int(n.ins[1].const))
    return None


def _flags(v, depth=0):
    """Is this a table of yes and no, or one multiplied by such a table? Most of it is then likely to be zero."""
    n = v.node
    if n is None or depth > 6:
        return False
    if n.op == "convert":
        return n.ins[0].dtype == np.bool_
    if n.op == "mul":
        return any(_flags(w, depth + 1) for w in n.ins if w.shape == v.shape)
    return n.op in ("broadcast", "reshape", "transpose", "slice", "copy") and _flags(n.ins[0], depth + 1)


class Nest:
    """A nest of loops being filled with statements. `pre[d]` runs inside d loops, before the next one starts."""

    def __init__(self, fn, shape, order=None):
        self.fn, self.shape = fn, tuple(shape)
        self.id = fn.nests
        fn.nests += 1
        self.dims = [d for d in (order if order is not None else range(len(shape))) if shape[d] != 1]
        self.var = {d: f"i{self.id}_{d}" for d in self.dims}
        self.level = {self.var[d]: k + 1 for k, d in enumerate(self.dims)}     # name -> how many loops it sits in
        self.idx = tuple(Ix({self.var[d]: 1}) if d in self.var else ZERO for d in range(len(shape)))
        self.pre = [[] for _ in range(len(self.dims) + 1)]
        self.post = [[] for _ in range(len(self.dims) + 1)]
        self.last = []                       # stores, after everything has been read
        self.memo, self.uses, self.toks = {}, [], []
        self.simd = True

    # -- text with indices still symbolic -------------------------------------------------------------------------------
    def ix(self, x):
        self.toks.append(x)
        return f"\x01{len(self.toks) - 1}\x02"

    def depth(self, x):
        return max([0] + [self.level[k] for k in x.t])

    def let(self, ctype, expr, depth):
        k = (ctype, expr, "let")
        if k not in self.memo:
            name = self.fn.name()
            self.pre[depth].append(f"const {ctype} {name} = {expr};")
            self.level[name] = depth
            self.memo[k] = name
        return self.memo[k]

    def as_ix(self, v, idx):
        """An integer value used as an index."""
        if v.splat is not None:
            return Ix(c=int(v.const))
        n = v.node
        if n is not None and v.n not in self.fn.stored:
            if n.op == "iota":
                return idx[n.p["dim"]]
            if n.op in ("add", "sub") and v.dtype.kind == "i" and all(a.shape == v.shape or a.splat is not None for a in n.ins):
                a, b = (self.as_ix(o, idx if o.shape == v.shape else ()) for o in n.ins)
                return a + (b if n.op == "add" else b * -1)
        s, d = self.val(v, idx)
        if v.dtype != np.int32:
            s = self.let("int32_t", f"(int32_t){s}", d)
        self.level.setdefault(s, d)
        return Ix({s: 1})

    # -- memory ---------------------------------------------------------------------------------------------------------
    def addr(self, v, idx, store=False):
        """C lvalue text and depth of element idx of a stored value."""
        lin, st = ZERO, 1
        for s, i in zip(reversed(v.shape), reversed(idx)):
            lin = lin + i * st
            st *= s
        root = self.fn.base(v)
        ident = lin.key() == self.linear().key() and v.shape == self.shape
        if store:
            self.fn.writes[root.n] = root
        else:
            self.fn.note_read(root, ident)
        const = "const " if not store else ""
        return f"(({const}{MT[str(v.dtype)]}*)\x03{root.n}\x04)[{self.ix(lin)}]", self.depth(lin)

    def linear(self):
        lin, st = ZERO, 1
        for s, i in zip(reversed(self.shape), reversed(self.idx)):
            lin = lin + i * st
            st *= s
        return lin

    def load(self, v, idx):
        s, d = self.addr(v, idx)
        if v.dtype == np.bool_:
            s += " != 0"
        return self.let(CT[str(v.dtype)], s, d), d

    def store(self, v, idx, x):
        s, _ = self.addr(v, idx, True)
        self.last.append(f"{s} = {x};")

    # -- values ---------------------------------------------------------------------------------------------------------
    def val(self, v, idx):
        """(C name or literal, depth) of element idx of v, computing it here unless it is stored."""
        if v.splat is not None:
            return lit(v.const, v.dtype), 0
        idx = tuple(ZERO if s == 1 else i for s, i in zip(v.shape, idx))
        k = (v.n, tuple(i.key() for i in idx))
        if k in self.memo:
            return self.memo[k]
        n = v.node
        inside = v.n in self.fn.mine and all(a.key() == b.key() for a, b in zip(idx, self.idx)) and v.shape == self.shape
        if v.const is not None or (v.n in self.fn.stored and not inside):
            r = self.load(v, idx)
        else:
            r = self.compute(n, v, idx)
        self.memo[k] = r
        return r

    def compute(self, n, v, idx):
        op, p = n.op, n.p
        if op == "broadcast":
            return self.val(n.ins[0], tuple(idx[d] for d in p["dims"]))
        if op == "transpose":
            r = [None] * len(idx)
            for k, d in enumerate(p["perm"]):
                r[d] = idx[k]
            return self.val(n.ins[0], tuple(r))
        if op == "slice":
            return self.val(n.ins[0], tuple(i * s + a for i, a, s in zip(idx, p["start"], p["step"])))
        if op == "rev":
            return self.val(n.ins[0], tuple(i * -1 + (s - 1) if d in p["dims"] else i for d, (i, s) in enumerate(zip(idx, v.shape))))
        if op == "iota":
            i = idx[p["dim"]]
            d = self.depth(i)
            return self.let(CT[str(v.dtype)], f"({CT[str(v.dtype)]})({self.ix(i)})", d), d
        if op == "reshape":
            w = n.ins[0]
            r = [ZERO] * len(w.shape)
            for ga, gb in split_reshape(w.shape, v.shape):
                real = [d for d in ga if w.shape[d] != 1]
                lin, st = ZERO, 1
                for d in reversed(gb):
                    lin = lin + idx[d] * st
                    st *= v.shape[d]
                if len(real) == 1:
                    r[real[0]] = lin
                elif real:
                    name = self.let("int32_t", self.ix(lin), self.depth(lin))
                    st = int(np.prod([w.shape[d] for d in real]))
                    for d in real:
                        st //= w.shape[d]
                        e = f"{name} / {st}" if st > 1 else name
                        q = self.let("int32_t", e if d == real[0] else f"({e}) % {w.shape[d]}", self.level[name])
                        r[d] = Ix({q: 1})
            return self.val(w, tuple(r))
        if op == "concat":
            d = p["dim"]
            assert not idx[d].t, "a concatenation read at a moving index has to be stored"
            c = idx[d].c
            for w in n.ins:
                if c < w.shape[d]:
                    return self.val(w, (*idx[:d], Ix(c=c), *idx[d + 1:]))
                c -= w.shape[d]
        if op == "gather":
            return self.gather(n, v, idx)
        if op == "dslice":
            w, r = n.ins[0], []
            for i, s, big, small in zip(idx, n.ins[1:], w.shape, v.shape):
                r.append(i + self.clamped(s, (), big - small) if big != small else i)
            return self.val(w, tuple(r))
        return self.element(n, v, idx)

    def clamped(self, s, idx, hi):
        """Index value kept inside 0..hi."""
        x = self.as_ix(s, idx)
        if not x.t:
            return Ix(c=min(max(x.c, 0), hi))
        r = _int_range(s)
        if r and r[0] >= 0 and r[1] <= hi:
            return x
        d = self.depth(x)
        return Ix({self.let("int32_t", f"clampi({self.ix(x)}, 0, {hi})", d): 1})

    def gather(self, n, v, idx):
        p, (w, ind) = n.p, n.ins
        batch = [idx[d] for d in range(len(idx)) if d not in p["offset"]]
        window = [d for d in range(len(w.shape)) if d not in p["collapsed"] and d not in p["obatch"]]
        r = [ZERO] * len(w.shape)
        ok, deep = [], 0
        for k, m in enumerate(p["map"]):
            hi = w.shape[m] - p["sizes"][m]
            at = (*batch, Ix(c=k))
            r[m] = self.clamped(ind, at, hi) if hi or p["fill"] is not None else ZERO
            if p["fill"] is not None:
                g = _int_range(ind)
                if not (g and g[0] >= 0 and g[1] <= hi):
                    x = self.as_ix(ind, at)
                    d = self.depth(x)
                    t = self.ix(x)
                    ok.append(f"(uint32_t)({t}) <= {hi}u")
                    deep = max(deep, d)
        for d, o in zip(window, p["offset"]):
            r[d] = r[d] + idx[o]
        for d, k in zip(p["obatch"], p["ibatch"]):
            r[d] = batch[k]
        x, dx = self.val(w, tuple(r))
        if ok:
            c = self.let("_Bool", " & ".join(f"({o})" for o in ok), deep)
            t = CT[str(v.dtype)]
            f = {"nan": "NAN", "True": "1", "False": "0", "inf": "INFINITY"}.get(p["fill"]) or lit(np.array(eval(p["fill"])), v.dtype)
            d = max(dx, deep)
            return self.let(t, f"{c} ? {x} : {f}", d), d
        return x, dx

    def element(self, n, v, idx):
        a, d = [], 0
        for w in n.ins:
            i = idx[len(idx) - len(w.shape):]
            s, e = self.val(w, tuple(ZERO if m == 1 else x for m, x in zip(w.shape, i)))
            a.append(s)
            d = max(d, e)
        if n.op == "threefry2x32":
            t = self.let("pair_t", f"threefry({', '.join(a)})", d)
            return self.let("uint32_t", f"{t}.{'ab'[n.outs.index(v)]}", d), d
        return self.let(CT[str(v.dtype)], scalar(n, a, v.dtype), d), d

    # -- text -----------------------------------------------------------------------------------------------------------
    def render(self):
        """Merge neighbouring loops that every access walks through as one, then write the loops out."""
        dims = list(self.dims)
        size = {self.var[d]: self.shape[d] for d in dims}
        order = [self.var[d] for d in dims]
        k = len(order) - 2
        pre, post = list(self.pre), list(self.post)
        gone = {}
        while k >= 0:
            a, b = order[k], order[k + 1]
            if not pre[k + 1] and not post[k + 1] and all(x.t.get(a, 0) == x.t.get(b, 0) * size[b] for x in self.toks):
                size[b] *= size[a]
                gone[a] = 1
                del order[k], pre[k + 1], post[k + 1]
            k -= 1
        text = [Ix({q: c for q, c in x.t.items() if q not in gone}, x.c).text() for x in self.toks]
        fix = lambda s: re.sub("\x01(\\d+)\x02", lambda m: text[int(m[1])], s)
        out = ["do {"]
        r = len(order)
        for d in range(r + 1):
            out += [fix(s) for s in pre[d]]
            if d == r:
                out += [fix(s) for s in self.last]
            if d < r:
                q = order[d]
                if d == r - 1 and self.simd:
                    out.append("_Pragma(\"clang loop vectorize(assume_safety)\")")
                out.append(f"for (int32_t {q} = 0; {q} < {size[q]}; {q}++) {{")
        for d in range(r, -1, -1):
            out += [fix(s) for s in post[d]]
            if d:
                out.append("}")
        out.append("} while (0);")
        return out


def scalar(n, a, t):
    """C for one elementwise operation. a: operand names; t: result type."""
    op, p = n.op, n.p
    s = n.ins[0].dtype
    f = s.kind == "f"
    small = s.itemsize < 4 and s != np.bool_
    if op in BIN:
        e = f"{a[0]} {BIN[op]} {a[1]}"
        return f"({CT[str(t)]})({e})" if small else e
    if op in CMP:
        return f"{a[0]} {CMP[op]} {a[1]}"
    if op in UN:
        return f"{UN[op]}({a[0]})"
    if op in ("max", "min"):
        return combine(op, a[0], a[1], t)
    if op == "select":
        return f"{a[0]} ? {a[1]} : {a[2]}"
    if op == "clamp":
        return combine("min", f"({combine('max', a[1], a[0], t)})", a[2], t)
    if op == "div":
        if f:
            return f"{a[0]} / {a[1]}"
        c = n.ins[1].splat
        if c is not None and int(c) not in (0, -1):
            return f"{a[0]} / {a[1]}"
        return f"({CT[str(t)]}){'idiv_' if s.kind == 'i' else 'udiv_'}({a[0]}, {a[1]})"
    if op == "rem":
        c = n.ins[1].splat
        if f:
            return f"fmod1_({a[0]})" if c is not None and abs(float(c)) == 1 else f"fmod_({a[0]}, {a[1]})"
        if c is not None and int(c) not in (0, -1):
            return f"{a[0]} % {a[1]}"
        return f"({CT[str(t)]}){'irem_' if s.kind == 'i' else 'urem_'}({a[0]}, {a[1]})"
    if op == "neg":
        return f"-{a[0]}" if f else f"({CT[str(t)]})(0u - (uint32_t){a[0]})"
    if op == "not":
        return f"!{a[0]}" if s == np.bool_ else f"({CT[str(t)]})~{a[0]}"
    if op == "abs":
        return f"__builtin_fabsf({a[0]})" if f else a[0] if s.kind == "u" else f"({a[0]} < 0 ? ({CT[str(t)]})(0u - (uint32_t){a[0]}) : {a[0]})"
    if op == "sign":
        return f"signf_({a[0]})" if f else f"({CT[str(t)]})(({a[0]} > 0) - ({a[0]} < 0))"
    if op in ("floor", "ceil", "sqrt"):
        return f"__builtin_{op}f({a[0]})"
    if op == "rsqrt":
        return f"1.f / __builtin_sqrtf({a[0]})"
    if op == "round":
        even = "EVEN" in str(p["rounding_method"]) or str(p["rounding_method"]) == "1"
        return f"round_{'even' if even else 'away'}({a[0]})"
    if op == "is_finite":
        return f"__builtin_fabsf({a[0]}) < INFINITY"
    if op == "square":
        return f"{a[0]} * {a[0]}"
    if op == "one_minus_square":
        return f"(1 + {a[0]}) * (1 - {a[0]})"
    if op == "atan2":
        return f"atan2_({a[0]}, {a[1]})"
    if op == "pow":
        e = n.ins[1]
        c = float(e.const) if e.splat is not None else None
        if c is not None:
            if c in (1., 2., 3., 4.):
                return " * ".join([a[0]] * int(c))
            if c == .5:
                return f"({a[0]} == -INFINITY ? INFINITY : __builtin_sqrtf({a[0]}) + 0.f)"
            if c == -.5:
                return f"1.f / __builtin_sqrtf({a[0]})"
            if c == -1.:
                return f"1.f / {a[0]}"
            if c == 1.5:
                return f"({a[0]} == -INFINITY ? INFINITY : {a[0]} * __builtin_sqrtf({a[0]}) + 0.f)"
            if abs(c) <= 4:
                return f"pow_small({a[0]}, {a[1] if e.dtype.kind == 'f' else '(float)' + a[1]})"
        return f"pow_({a[0]}, {a[1] if e.dtype.kind == 'f' else '(float)' + a[1]})"
    if op == "integer_pow":
        y = int(p["y"])
        def power(k):
            return "1" if k == 0 else a[0] if k == 1 else f"({power(k // 2)} * {power(k // 2)}" + (f" * {a[0]})" if k % 2 else ")")
        return power(y) if y >= 0 else f"1.f / {power(-y)}"
    if op == "polynomial":
        e = a[-1]
        for c in a[-2:0:-1]:
            e = f"({e} * {a[0]} + {c})"
        return e
    if op == "nextafter":
        return f"nextafter_({a[0]}, {a[1]})"
    if op == "fmuladd":
        return f"{a[0]} * {a[1]} + {a[2]}"
    if op in ("shift_left", "shift_right_logical", "shift_right_arithmetic"):
        if s.itemsize != 4:
            raise NotImplementedError("shifts of small integers")
        c = n.ins[1].splat
        if c is not None and 0 <= int(c) < 32:
            sh = {"shift_left": f"(uint32_t){a[0]} << {int(c)}", "shift_right_logical": f"(uint32_t){a[0]} >> {int(c)}",
                  "shift_right_arithmetic": f"(int32_t){a[0]} >> {int(c)}"}[op]
            return f"({CT[str(t)]})({sh})"
        g = {"shift_left": "shl_", "shift_right_logical": "shr_", "shift_right_arithmetic": "sar_"}[op]
        return f"({CT[str(t)]}){g}({a[0]}, (uint32_t){a[1]})"
    if op == "population_count":
        return f"({CT[str(t)]})__builtin_popcount((uint32_t){a[0]})"
    if op == "clz":
        return f"({a[0]} ? __builtin_clz((uint32_t){a[0]}) : 32)"
    if op == "bitcast":
        if s == t or {s.kind, t.kind} <= {"i", "u"}:
            return f"({CT[str(t)]}){a[0]}"
        return f"b2f((uint32_t){a[0]})" if t.kind == "f" else f"({CT[str(t)]})f2b({a[0]})"
    if op == "convert":
        if t == np.bool_:
            return f"{a[0]} != 0"
        if f and t.kind in "iu":
            if t.itemsize == 4:
                return f"{'f2i_' if t.kind == 'i' else 'f2u_'}({a[0]})"
            i = np.iinfo(t)
            return f"({CT[str(t)]})clampi(f2i_({a[0]}), {i.min}, {i.max})"
        return f"({CT[str(t)]}){a[0]}"
    if op in ("lt_to", "le_to", "eq_to"):
        c = {"lt_to": "<", "le_to": "<=", "eq_to": "=="}[op]
        return f"total_({a[0]}) {c} total_({a[1]})" if f else f"{a[0]} {c} {a[1]}"
    raise NotImplementedError(op)


class Function:
    """The C function of one group."""

    def __init__(self, plan, group, mod):
        self.plan, self.g, self.mod = plan, group, mod
        self.stored = plan.stored
        self.mine = {v.n for v in group.store}
        self.count, self.nests = 0, 0
        self.reads, self.writes = {}, {}      # root value -> read only at the loop's own index?
        self.vals = {}
        self.lines, self.init = [], []
        self.scratch = []
        self.inplace = None

    def name(self):
        self.count += 1
        return f"v{self.count}"

    def base(self, v):
        while v.n in self.plan.alias:
            v = self.plan.alias[v.n]
        self.vals[v.n] = v
        return v

    def note_read(self, v, ident):
        self.reads[v.n] = self.reads.get(v.n, True) and ident

    def tmp(self, bytes_):
        self.scratch.append(bytes_)
        return f"\x05{len(self.scratch) - 1}\x06"

    def build(self):
        g = self.g
        getattr(self, "do_" + g.op)()
        return self

    # -- loops ----------------------------------------------------------------------------------------------------------
    def do_loop(self):
        g = self.g
        N = Nest(self, g.shape)
        for v in g.store:
            x, _ = N.val(v, N.idx)
            N.store(v, N.idx, x)
        before = []
        for n in g.reduce:
            v, w, ax, kind = n.ins[0], n.outs[0], n.p["axes"], n.p["kind"]
            x, _ = N.val(v, N.idx)
            t = w.dtype
            kept = [d for d in range(len(v.shape)) if d not in ax]
            out = tuple(N.idx[d] for d in kept)
            at = len([d for d in N.dims if d in kept])
            if all(d in kept for d in N.dims[:at]):          # the summed loops are the inner ones
                acc = self.name()
                c = "uint32_t" if t == np.bool_ else CT[str(t)]
                N.pre[at].append(f"{c} {acc} = {identity(kind, t)};")
                N.pre[-1].append(f"{acc} = {self.step(kind, acc, x, t)};")
                s, _ = N.addr(w, out, True)
                N.post[at].append(f"{s} = {acc};")
            else:
                I = Nest(self, w.shape)
                I.store(w, I.idx, identity(kind, t))
                before.append(I)
                s, _ = N.addr(w, out, True)
                N.last.append(f"{s} = {combine(kind, s, x, t)};")
                if N.dims[-1] not in kept:
                    N.simd = False
        for I in before:
            self.lines += I.render()
        self.lines += N.render()

    @staticmethod
    def step(kind, a, x, t):
        # sums may be regrouped: the order is fixed when the module is compiled, so runs still repeat exactly
        if t.kind == "f" and kind in ("add", "mul"):
            return f"r{kind}_({a}, {x})"
        return combine(kind, a, x, t)

    # -- the others -----------------------------------------------------------------------------------------------------
    def do_concat(self):
        n = self.g.node
        d, w = n.p["dim"], n.outs[0]
        same = all(v.shape == n.ins[0].shape for v in n.ins) and len(n.ins) <= 16 and n.ins[0].shape[d] <= 4 and len(n.ins[0].shape) > 1
        at, N = 0, None
        for v in n.ins:
            if N is None or not same:
                if N:
                    self.lines += N.render()
                N = Nest(self, v.shape)
            x, _ = N.val(v, N.idx)
            N.store(w, tuple(i + at if k == d else i for k, i in enumerate(N.idx)), x)
            at += v.shape[d]
        self.lines += N.render()

    def do_pad(self):
        n = self.g.node
        v, f = n.ins
        w = n.outs[0]
        I = Nest(self, w.shape)
        I.store(w, I.idx, I.val(f, ())[0])
        N = Nest(self, v.shape)
        x, _ = N.val(v, N.idx)
        N.store(w, tuple(i * (c[2] + 1) + c[0] for i, c in zip(N.idx, n.p["cfg"])), x)
        self.lines += I.render() + N.render()

    def start_from(self, v, w):
        """Copy operand v to result w first, unless the two share memory."""
        I = Nest(self, w.shape)
        if v.const is None:
            a = self.base(v)
            self.inplace = (a, w)
            self.init.append(f"__builtin_memcpy((void*)\x03{w.n}\x04, (const void*)\x03{a.n}\x04, {w.size * w.dtype.itemsize});")
            self.writes[w.n] = self.vals[w.n] = w
        else:
            x, _ = I.val(v, I.idx)
            I.store(w, I.idx, x)
            self.lines += I.render()

    def do_scatter(self):
        n = self.g.node
        p, (v, ind, u), w = n.p, n.ins, n.outs[0]
        self.start_from(v, w)
        N = Nest(self, u.shape)
        N.simd = False
        batch = [N.idx[d] for d in range(len(u.shape)) if d not in p["window"]]
        window = [d for d in range(len(v.shape)) if d not in p["inserted"] and d not in p["obatch"]]
        r, size = [ZERO] * len(v.shape), [1] * len(v.shape)
        for d, k in zip(window, p["window"]):
            size[d] = u.shape[k]
        rng = _int_range(ind)
        for k, m in enumerate(p["map"]):
            hi = v.shape[m] - size[m]
            at = (*batch, Ix(c=k))
            if p["clip"]:
                r[m] = N.clamped(ind, at, hi)
                continue
            x = N.as_ix(ind, at)
            if not (rng and rng[0] >= 0 and rng[1] <= hi):
                d = N.depth(x)
                N.pre[d].append(f"if ((uint32_t)({N.ix(x)}) > {hi}u) continue;")
            r[m] = x
        for d, k in zip(window, p["window"]):
            r[d] = r[d] + N.idx[k]
        for d, k in zip(p["obatch"], p["ibatch"]):
            r[d] = batch[k]
        s, _ = N.addr(w, tuple(r), True)
        x, _ = N.val(u, N.idx)
        kind = p["kind"]
        N.last.append(f"{s} = {x if kind == 'set' else combine(kind, s, x, w.dtype)};")
        if N.dims and N.dims[-1] in p["window"]:
            N.simd = True
        self.lines += N.render()

    def do_dus(self):
        n = self.g.node
        v, u, starts, w = n.ins[0], n.ins[1], n.ins[2:], n.outs[0]
        self.start_from(v, w)
        N = Nest(self, u.shape)
        r = tuple(i + N.clamped(s, (), big - small) if big != small else i
                  for i, s, big, small in zip(N.idx, starts, w.shape, u.shape))
        x, _ = N.val(u, N.idx)
        N.store(w, r, x)
        self.lines += N.render()

    def do_cum(self):
        n = self.g.node
        v, w, ax, kind = n.ins[0], n.outs[0], n.p["axis"], n.p["kind"]
        order = [d for d in range(len(v.shape)) if d != ax] + [ax] if v.shape[ax] > 1 and all(s == 1 for s in v.shape[ax + 1:]) else None
        N = Nest(self, v.shape, order)
        idx = list(N.idx)
        if n.p["reverse"] and v.shape[ax] > 1:
            idx[ax] = idx[ax] * -1 + (v.shape[ax] - 1)
        idx = tuple(idx)
        x, _ = N.val(v, idx)
        t = w.dtype
        if N.dims and N.dims[-1] == ax:
            N.simd = False
            acc = self.name()
            N.pre[len(N.dims) - 1].append(f"{CT[str(t)]} {acc} = {identity(kind, t)};")
            N.pre[-1].append(f"{acc} = {combine(kind, acc, x, t)};")
            N.store(w, idx, acc)
        elif v.shape[ax] == 1:
            N.store(w, idx, x)
        else:
            s, _ = N.addr(w, idx, True)
            back = list(idx)
            back[ax] = back[ax] + (1 if n.p["reverse"] else -1)
            q, _ = N.addr(w, tuple(back), True)
            N.last.append(f"{s} = {N.var[ax]} == 0 ? {x} : {combine(kind, q, x, t)};")
            N.toks.append(Ix({N.var[ax]: 1}))           # the row number is used by itself: keep this loop separate
        self.lines += N.render()

    def do_argbest(self):
        n = self.g.node
        v, w, ax, kind = n.ins[0], n.outs[0], n.p["axis"], n.p["kind"]
        N = Nest(self, v.shape, [d for d in range(len(v.shape)) if d != ax] + [ax])
        N.simd = False
        out = tuple(i for d, i in enumerate(N.idx) if d != ax)
        if v.shape[ax] == 1:
            N.store(w, out, "0")
        else:
            x, _ = N.val(v, N.idx)
            t = v.dtype
            best, at = self.name(), self.name()
            k = len(N.dims) - 1
            N.pre[k].append(f"{CT[str(t)]} {best} = {identity(kind, t)}; int32_t {at} = 0;")
            c = f"{x} {'>' if kind == 'max' else '<'} {best}"
            if t.kind == "f":
                c = f"({c}) | (({x} != {x}) & ({best} == {best}))"
            i = N.ix(N.idx[ax])
            b = self.name()
            N.pre[-1].append(f"const _Bool {b} = {c}; {best} = {b} ? {x} : {best}; {at} = {b} ? {i} : {at};")
            s, _ = N.addr(w, out, True)
            N.post[k].append(f"{s} = {at};")
        self.lines += N.render()

    def do_dot(self):
        n = self.g.node
        p, (a, b), w = n.p, n.ins, n.outs[0]
        fa = [d for d in range(len(a.shape)) if d not in p["lc"] and d not in p["lb"]]
        fb = [d for d in range(len(b.shape)) if d not in p["rc"] and d not in p["rb"]]
        nb, nc = len(p["lb"]), len(p["lc"])
        nw = len(w.shape)
        shape = [*w.shape, *(a.shape[d] for d in p["lc"])]
        ia, ib = [0] * len(a.shape), [0] * len(b.shape)
        for k in range(nb):
            ia[p["lb"][k]] = ib[p["rb"][k]] = k
        for k, d in enumerate(fa):
            ia[d] = nb + k
        for k, d in enumerate(fb):
            ib[d] = nb + len(fa) + k
        for k in range(nc):
            ia[p["lc"][k]] = ib[p["rc"][k]] = nw + k
        # innermost loop: the longest one that all three walk through in steps of 0 or 1
        def stride(dims, sh, d):
            st = 0
            f = 1
            for q, s in zip(reversed(dims), reversed(sh)):
                if q == d:
                    st += f
                f *= s
            return st
        best = max((d for d in range(len(shape)) if shape[d] > 1), default=None,
                   key=lambda d: (sum(s in (0, 1) for s in (stride(ia, a.shape, d), stride(ib, b.shape, d))) + (stride(list(range(nw)), w.shape, d) in (0, 1)),
                                  min(shape[d], 16), d < nw))
        free, con = [d for d in range(nw) if d != best], [d for d in range(nw, len(shape)) if d != best]
        order = free + con + ([best] if best is not None else [])
        # rows of a matrix added up where a flag says so: ask the flag first. (Nothing times infinity is nothing here, not nan.)
        for v, q, r in ((a, ia, ib), (b, ib, ia)):
            wide = [d for d in range(nw) if d not in q and shape[d] >= 8]
            if len(wide) == 1 and w.dtype.kind == "f" and _flags(v) and any(d >= nw and shape[d] > 1 for d in q):
                order = [d for d in range(len(shape)) if d in q] + [d for d in range(nw) if d not in q and d != wide[0]] + wide
                break
        else:
            wide = None
        N = Nest(self, shape, order)
        x, dx = N.val(a, tuple(N.idx[k] for k in ia))
        y, dy = N.val(b, tuple(N.idx[k] for k in ib))
        t = w.dtype
        out = N.idx[:nw]
        mul = f"{x} & {y}" if t == np.bool_ else f"{x} * {y}"
        kind = "or" if t == np.bool_ else "add"
        summed = [d for d in N.dims if d >= nw]
        at = len(N.dims) - len(summed)
        if not summed:
            N.store(w, out, mul)
        elif all(d < nw for d in N.dims[:at]):
            acc = self.name()
            N.pre[at].append(f"{CT[str(t)]} {acc} = {lit(0, t)};")
            N.pre[-1].append(f"{acc} = {self.step(kind, acc, mul, t)};")
            s, _ = N.addr(w, out, True)
            N.post[at].append(f"{s} = {acc};")
        else:
            I = Nest(self, w.shape)
            I.store(w, I.idx, lit(0, t))
            self.lines += I.render()
            s, _ = N.addr(w, out, True)
            N.last.append(f"{s} = {s} {'|' if kind == 'or' else '+'} {mul};")
            if wide:
                flag, d = (x, dx) if v is a else (y, dy)
                if d < len(N.dims):
                    N.pre[d].append(f"if ({flag} == 0) continue;")
        self.lines += N.render()

    def _key(self, v, x, flip=False):
        k = f"key_f({x})" if v.dtype.kind == "f" else f"(uint32_t){x}" if v.dtype.kind != "i" else f"key_i({x})"
        return f"~{k}" if flip else k

    def _order(self, vs, dim, flip=False, most=None):
        """Loops over all other dimensions; leaves the order of each line in `perm`. Returns (nest, perm text)."""
        sh = vs[0].shape
        n = sh[dim]
        keys, perm, tmp = self.tmp(4 * n * len(vs)), self.tmp(4 * n), self.tmp(4 * n)
        outer = tuple(1 if d == dim else s for d, s in enumerate(sh))
        O = Nest(self, outer)
        O.simd = False
        body = []
        for k, v in enumerate(vs):
            K = Nest(self, tuple(s if d == dim else 1 for d, s in enumerate(sh)))
            K.level.update({q: 0 for q in O.level})
            x, _ = K.val(v, tuple(K.idx[d] if d == dim else O.idx[d] for d in range(len(sh))))
            K.last.append(f"((uint32_t*){keys})[{K.ix(K.idx[dim] + k * n)}] = {self._key(v, x, flip)};")
            body += K.render()
        if most and most <= 16 and n > 24:
            body.append(f"least_perm((const uint32_t*){keys}, {n}, {most}, (uint32_t*){perm}, (uint32_t*){tmp});")
            return O, body, perm
        body.append(f"sort_perm((const uint32_t*){keys}, {len(vs)}, {n}, (uint32_t*){perm}, (uint32_t*){tmp});")
        return O, body, perm

    def _sorted(self, O, body, perm, dim, m, sh, puts):
        W = Nest(self, tuple(m if d == dim else 1 for d in range(len(sh))))
        W.level.update({q: 0 for q in O.level})
        W.simd = False
        j = W.let("int32_t", f"((const int32_t*){perm})[{W.ix(W.idx[dim])}]", W.depth(W.idx[dim]))
        for v, w in puts:
            at = tuple(W.idx[d] if d == dim else O.idx[d] for d in range(len(sh)))
            x = j if v is None else W.val(v, tuple(Ix({j: 1}) if d == dim else O.idx[d] for d in range(len(sh))))[0]
            W.store(w, at, x)
        O.pre[-1] += body + W.render()
        O.toks += [Ix({q: 1}) for q in O.var.values()]         # used by name inside
        self.lines += O.render()

    def do_sort(self):
        n = self.g.node
        dim = n.p["dim"]
        O, body, perm = self._order(n.ins[:n.p["keys"]], dim)
        puts = [(v, w) for v, w in zip(n.ins, n.outs) if w.n in self.plan.readers]
        self._sorted(O, body, perm, dim, n.ins[0].shape[dim], n.ins[0].shape, puts)

    def do_top_k(self):
        n = self.g.node
        dim = n.p["dim"]
        O, body, perm = self._order(n.ins, dim, True, n.p["k"])
        puts = [(v, w) for v, w in zip((n.ins[0], None), n.outs) if w.n in self.plan.readers]
        self._sorted(O, body, perm, dim, n.p["k"], n.ins[0].shape, puts)

    def do_window(self):
        n = self.g.node
        v, w, p = n.ins[0], n.outs[0], n.p
        r = len(w.shape)
        N = Nest(self, (*w.shape, *p["size"]))
        N.simd = False
        t, acc = w.dtype, self.name()
        at = len([d for d in N.dims if d < r])
        idx = []
        for d in range(r):
            i = N.idx[d] * p["stride"][d] + N.idx[r + d] + -p["lo"][d]
            if p["lo"][d] or (w.shape[d] - 1) * p["stride"][d] + p["size"][d] > v.shape[d]:
                N.pre[N.depth(i)].append(f"if ((uint32_t)({N.ix(i)}) >= {v.shape[d]}u) continue;")
            idx.append(i)
        N.pre[at].insert(0, f"{CT[str(t)]} {acc} = {identity(p['kind'], t)};")
        x, _ = N.val(v, tuple(idx))
        N.pre[-1].append(f"{acc} = {combine(p['kind'], acc, x, t)};")
        s, _ = N.addr(w, N.idx[:r], True)
        N.post[at].append(f"{s} = {acc};")
        self.lines += N.render()


# ---- memory ------------------------------------------------------------------------------------------------------------

class Buf:
    """A stretch of memory. Fixed ones (state, inputs, outputs) have their place from the start."""
    __slots__ = ("id", "size", "first", "last", "at", "name")

    def __init__(self, id, size, at=None, name=None):
        self.id, self.size, self.at, self.first, self.last, self.name = id, size, at, None, None, name


class Loc:
    __slots__ = ("buf", "off")

    def __init__(self, buf, off=""):
        self.buf, self.off = buf, off

    def text(self):
        return f"({self.buf.name}{self.off})"

    def same(self, o):
        return self.buf is o.buf and self.off == o.off


class Module:
    """Collects entry points that share constants, scratch memory and helper functions."""

    def __init__(self):
        self.bufs, self.fixed, self.consts, self.funcs, self.known = [], [], {}, [], {}
        self.t, self.scans, self.loops = 0, 0, []
        self.entries, self.stats, self.fixed_size = [], collections.Counter(), 64

    # -- buffers --------------------------------------------------------------------------------------------------------
    def place(self, bytes_):
        """A fixed place that keeps its content between calls."""
        b = Buf(len(self.bufs), bytes_, self.fixed_size)
        b.name = f"(M+{self.fixed_size})"
        self.fixed_size += (bytes_ + 15) // 16 * 16
        self.fixed.append(b)
        return Loc(b)

    def alloc(self, bytes_):
        b = Buf(len(self.bufs), max(bytes_, 1))
        b.name = f"(M+B{b.id})"
        self.bufs.append(b)
        self.touch(b)
        return Loc(b)

    def touch(self, b):
        if b.at is None:
            b.first = self.t if b.first is None else b.first
            b.last = self.t
            for f in self.loops:
                f.add(b)

    def const(self, v):
        data = v.array().astype(np.uint8 if v.dtype == np.bool_ else v.dtype).tobytes()
        h = hashlib.sha1(data).hexdigest()
        if h not in self.consts:
            self.consts[h] = (f"K{len(self.consts)}", data)
        return Loc(Buf(-1, len(data), -1, f"((uint8_t*){self.consts[h][0]})"))

    def layout(self):
        """Offsets for all scratch buffers: biggest first, lowest gap that is free for the whole lifetime."""
        placed, top = [], (self.fixed_size + 63) // 64 * 64
        base = top
        for b in sorted(self.bufs, key=lambda b: (-b.size, b.first)):
            size = (b.size + 15) // 16 * 16
            busy = sorted((o.at, o.at + (o.size + 15) // 16 * 16) for o in placed if o.first <= b.last and b.first <= o.last)
            at = base
            for lo, hi in busy:
                if at + size <= lo:
                    break
                at = max(at, hi)
            b.at = at
            placed.append(b)
            top = max(top, at + size)
        return top

    # -- bodies ---------------------------------------------------------------------------------------------------------
    def entry(self, name, body, in_locs, free, targets, cold=False, tidy=()):
        """cold: runs once in a while, so make it small rather than fast. tidy: (place, count) of floats to pass through `tidy`."""
        out, self.cold = [], cold
        self.body(body, in_locs, free, targets, out, name)
        out += [f"tidy((uint32_t*){l.text()}, {n});" for l, n in tidy]
        self.entries.append((name, out))
        self.t += 1

    def body(self, body, in_locs, free, targets, out, tag):
        """Append the calls that run `body` to `out`. free[i]: input i may be overwritten once nobody reads it.
        targets[k]: where result k is wanted. All results are there afterwards; returns nothing."""
        plan = Plan(body)
        fns = [Function(plan, g, self).build() if g.op not in CONTROL else None for g in plan.groups]
        loc, own = {}, {}
        for v, l, f in zip(body.ins, in_locs, free):
            if v.const is None:
                loc[v.n], own[v.n] = l, f
        def root(v):
            while v.n in plan.alias:
                v = plan.alias[v.n]
            return v
        END = len(fns)
        last, lined = {}, {}                   # last group reading a value; does that group read it only in step
        for k, (g, f) in enumerate(zip(plan.groups, fns)):
            if f is None:
                for v in g.node.ins:
                    if v.const is None:
                        r = root(v)
                        if r.const is None:
                            last[r.n], lined[r.n] = k, False
            else:
                for n, ident in f.reads.items():
                    last[n], lined[n] = k, ident and g.op == "loop"
                if f.inplace:
                    a = f.inplace[0]
                    if last.get(a.n) != k:
                        last[a.n], lined[a.n] = k, False
        wanted = {}
        for i, v in enumerate(body.outs):
            r = root(v)
            home = targets[i] is not None and r.n in loc and loc[r.n].same(targets[i])
            if r.const is not None:
                continue
            last[r.n], lined[r.n] = END, False                # must survive to the end
            if not home and targets[i] is not None and r.n not in loc and r.n not in wanted:
                wanted[r.n] = targets[i]
        held = collections.defaultdict(list)          # buffer -> values living in it
        for v in body.ins:
            if v.n in loc:
                held[loc[v.n].buf].append(v.n)

        def can_overwrite(b, k, me=None, step=True, skip=()):
            """May group k write over buffer b?"""
            for n in held[b]:
                if n == me or n in skip:
                    continue
                e = last.get(n, -1)
                if not own.get(n, False) or e > k or (e == k and not (step and lined[n])):
                    return False
            return True

        def where(v, k, step):
            """Memory for a new value: its final place if that is free already, else scratch."""
            w = wanted.get(v.n)
            if w is not None and can_overwrite(w.buf, k, step=step):
                l = w
                self.stats["written in place"] += 1
            else:
                l = self.alloc(v.size * v.dtype.itemsize)
            put(v, l)
            return l

        def put(v, l):
            loc[v.n], own[v.n] = l, True
            held[l.buf].append(v.n)

        def at(v):
            r = root(v)
            return self.const(r) if r.const is not None else loc[r.n]

        for k, (g, f) in enumerate(zip(plan.groups, fns)):
            self.t += 1
            if f is None:
                self.control(g.node, k, dict(plan=plan, loc=loc, own=own, last=last, root=root, at=at, put=put, where=where,
                                             can=can_overwrite, held=held, wanted=wanted), out, tag)
                continue
            init = f.init
            if f.inplace:
                a, w = f.inplace
                l = loc.get(a.n)
                if l is not None and a.const is None and a.n not in f.reads and can_overwrite(l.buf, k, me=a.n, step=False) \
                        and own.get(a.n) and last[a.n] == k:
                    put(w, l)
                    own[a.n] = False
                    held[l.buf].remove(a.n)
                    init = []
                    self.stats["updated in place"] += 1
            for n, v in f.writes.items():
                if n not in loc:
                    where(v, k, g.op == "loop")
            for n in {**f.reads, **f.writes}:
                if n in loc:
                    self.touch(loc[n].buf)
            if f.inplace and f.inplace[0].n in loc:
                self.touch(loc[f.inplace[0].n].buf)
            tmp = [self.alloc(b) for b in f.scratch]
            text = "\n".join(init + f.lines)
            text = re.sub("\x03(\\d+)\x04", lambda m: at(f.vals[int(m[1])]).text(), text)
            text = re.sub("\x05(\\d+)\x06", lambda m: tmp[int(m[1])].text(), text)
            out.append(self.function(text, g, tag))

        self.t += 1
        moves = []
        for v, t in zip(body.outs, targets):
            if t is None:
                continue
            r = root(v)
            if r.const is not None:
                moves.append((t, None, v))
            elif not loc[r.n].same(t):
                moves.append((t, loc[r.n], v))
                self.touch(loc[r.n].buf)
            self.touch(t.buf)
        self.moves(moves, out)

    def moves(self, moves, out):
        """Copies that behave as if done all at once."""
        moves = list(moves)
        while moves:
            for m in moves:
                if not any(o is not m and o[1] is not None and o[1].buf is m[0].buf for o in moves):
                    break
            else:
                m = moves[0]
                t = self.alloc(m[2].size * m[2].dtype.itemsize)
                for i, o in enumerate(moves):
                    if o[1] is not None and o[1].same(m[1]) and o[2].size == m[2].size:
                        moves[i] = (o[0], t, o[2])
                out.append(f"__builtin_memcpy({t.text()}, {m[1].text()}, {m[2].size * m[2].dtype.itemsize});")
                continue
            moves.remove(m)
            self.fill(m[0], m[1], m[2], out)

    def fill(self, dst, src, v, out):
        size = v.size * v.dtype.itemsize
        if src is None and v.splat is not None:
            t = MT[str(v.dtype)]
            x = lit(v.const, v.dtype)
            if v.size == 1:
                out.append(f"*({t}*){dst.text()} = {x};")
            elif not np.any(np.frombuffer(v.const.tobytes(), np.uint8)):
                out.append(f"__builtin_memset({dst.text()}, 0, {size});")
            else:
                out.append(f"for (int i = 0; i < {v.size}; i++) (({t}*){dst.text()})[i] = {x};")
            return
        self.stats["bytes copied"] += size
        src = src or self.const(v)
        if v.size == 1 and v.dtype.itemsize == 4:
            out.append(f"*(uint32_t*){dst.text()} = *(const uint32_t*){src.text()};")
        else:
            out.append(f"__builtin_memcpy({dst.text()}, {src.text()}, {size});")

    def function(self, text, g, tag):
        scans = sorted(set(re.findall(r"\bs(\d+)_", text)), key=int)
        head = "".join(f"const int32_t s{i}_ = S{i};\n" for i in scans)
        if text in self.known:
            return self.known[text] + "();"
        name = f"g{len(self.funcs)}_{re.sub('[^a-zA-Z0-9]+', '_', tag)}_{g.op}"
        src = next((n.src for n in ([g.node] if g.node else [v.node for v in g.store] + g.reduce) if n is not None and n.src), "")
        self.funcs.append(f"// {g.op} {list(g.shape)} {src}\nstatic {"COLD" if self.cold else "SLOW"} void {name}(void) {{\n{head}{text}\n}}")
        self.known[text] = name
        self.stats["functions"] += 1
        return name + "();"

    # -- control flow ---------------------------------------------------------------------------------------------------
    def control(self, n, k, c, out, tag):
        loc, own, last, root, at, put, where, can, wanted = (c[q] for q in ("loc", "own", "last", "root", "at", "put", "where", "can", "wanted"))
        for v in n.ins:
            if v.const is None and root(v).const is None:
                self.touch(at(v).buf)

        def dying(v):
            """Is v read for the last time here, from memory we may reuse, by one operand only?"""
            if v.const is not None:
                return False
            r = root(v)
            if r.const is not None or not own.get(r.n) or last.get(r.n) != k:
                return False
            l = loc[r.n]
            return sum(root(o).n == r.n for o in n.ins if o.const is None) == 1 and can(l.buf, k, me=r.n, step=False)

        if n.op == "cond":
            i, args = n.ins[0], n.ins[1:]
            free = [dying(v) for v in args]
            outs = []
            for q, v in enumerate(n.outs):
                w, l = wanted.get(v.n), None
                skip = [root(a).n for a, f in zip(args, free) if f]
                if w is not None and can(w.buf, k, step=False, skip=skip) and not any(o.buf is w.buf for o in outs):
                    l = w
                else:
                    for b in n.bodies:                       # a branch that hands an argument through unchanged
                        o = b.outs[q]
                        for j, a in enumerate(b.ins):
                            if l is None and o is a and free[j] and a.const is None and not any(x.buf is at(args[j]).buf for x in outs):
                                l = at(args[j])
                l = l or self.alloc(v.size * v.dtype.itemsize)
                outs.append(l)
            pre = [at(a) if a.const is None else None for a in args]
            if len(n.bodies) == 2:
                out.append(f"if (*(const int32_t*){at(i).text()} <= 0) {{" if i.dtype != np.bool_ else f"if (!*(const uint8_t*){at(i).text()}) {{")
            else:
                out.append(f"switch (clampi(*(const int32_t*){at(i).text()}, 0, {len(n.bodies) - 1})) {{")
            for j, b in enumerate(n.bodies):
                if len(n.bodies) != 2:
                    out.append(f"case {j}: {{")
                elif j:
                    out.append("} else {")
                self.body(b, pre, free, outs, out, tag)
                if len(n.bodies) != 2:
                    out.append("break; }")
            out.append("}")
            self.t += 1
            for v, l in zip(n.outs, outs):
                self.release(l, c)
                put(v, l)
                self.touch(l.buf)
            return

        # loops: slots hold the carry
        if n.op == "while":
            nc, nb = n.p["nc"], n.p["nb"]
            cc, bc, init, xs = n.ins[:nc], n.ins[nc:nc + nb], n.ins[nc + nb:], []
            cond, body = n.bodies
            first = nb
        else:
            nc, nr = n.p["nc"], n.p["nr"]
            bc, init, xs = n.ins[:nc], n.ins[nc:nc + nr], n.ins[nc + nr:]
            body, first = n.bodies[0], nc
        nr = len(init)
        still = [body.outs[q] is body.ins[first + q] for q in range(nr)]
        slots, moves = [], []
        for q, (v, w) in enumerate(zip(init, n.outs)):
            if still[q]:
                slots.append(at(v))
                continue
            want, l = wanted.get(w.n), None
            here = None if v.const is not None or root(v).const is not None else at(v)
            others = [at(o) for j, o in enumerate(n.ins) if o.const is None and root(o).const is None and o is not v]
            if want is not None and not any(o.buf is want.buf for o in (*others, *slots)):
                skip = [root(v).n] if here is not None and here.same(want) and dying(v) else []
                if can(want.buf, k, step=False, skip=skip):
                    l = want
            if l is None and here is not None and dying(v) and not any(o.buf is here.buf for o in slots):
                l = here
            l = l or self.alloc(v.size * v.dtype.itemsize)
            slots.append(l)
            if here is None or not here.same(l):
                moves.append((l, here, v))
        self.moves(moves, out)
        self.t += 1
        ys = []
        for v in n.outs[nr:]:
            l = where(v, k, False)
            ys.append(l)
        t0 = self.t
        self.loops.append(set())
        for l in (*slots, *ys):
            self.touch(l.buf)
        if n.op == "while":
            flag = self.alloc(1)
            out.append("for (;;) {")
            self.body(cond, [at(v) if v.const is None else None for v in cc] + slots, [False] * len(cond.ins), [flag], out, tag)
            out.append(f"if (!*(const uint8_t*){flag.text()}) break;")
            self.t += 1
            self.body(body, [at(v) if v.const is None else None for v in bc] + slots,
                      [False] * nb + [not s for s in still], [None if s else l for s, l in zip(still, slots)], out, tag)
            out.append("}")
        else:
            s = self.scans
            self.scans += 1
            N = n.p["length"]
            out.append(f"for (S{s} = {N - 1 if n.p['reverse'] else 0}; {f'S{s} >= 0; S{s}--' if n.p['reverse'] else f'S{s} < {N}; S{s}++'}) {{")
            out.append(f"const int32_t s{s}_ = S{s}; (void)s{s}_;")
            def part(l, v):
                return Loc(l.buf, f"{l.off}+s{s}_*{v.size // N * v.dtype.itemsize}")
            x = [part(at(v), v) if v.splat is None else None for v in xs]
            self.body(body, [at(v) if v.const is None else None for v in bc] + slots + x,
                      [False] * nc + [not q for q in still] + [False] * len(xs),
                      [None if q else l for q, l in zip(still, slots)] + [part(l, v) for l, v in zip(ys, n.outs[nr:])], out, tag)
            out.append("}")
        self.t += 1
        for b in self.loops.pop():
            if b.first <= t0:                    # everything from outside has to last through every turn
                b.last = self.t
                for f in self.loops:
                    f.add(b)
        for q, (v, l) in enumerate(zip(n.outs, slots)):
            if still[q]:
                if init[q].const is not None:
                    l2 = self.alloc(v.size * v.dtype.itemsize)
                    self.fill(l2, None, init[q], out)
                    put(v, l2)
                else:                            # unchanged: another name for the same memory
                    c["loc"][v.n], c["own"][v.n] = l, False
                    r = root(init[q])
                    c["held"][l.buf].append(v.n)
                    if v.n in last:
                        last[r.n] = max(last.get(r.n, -1), last[v.n])
            else:
                self.release(l, c)
                put(v, l)
                self.touch(l.buf)

    @staticmethod
    def release(l, c):
        """Values that lived here are dead now."""
        c["held"][l.buf] = []

    def tables(self, bin_path):
        """Assembler text and the bytes it pulls in: all constant arrays."""
        o, blob = [], b""
        for name, data in self.consts.values():
            o.append(f'.section .rodata.{name},"",@\n.globl {name}\n.type {name},@object\n.p2align 4\n{name}:\n'
                     f'.incbin "{bin_path}", {len(blob)}, {len(data)}\n.size {name}, {len(data)}\n')
            blob += data
        return "\n".join(o), blob

    # -- the file -------------------------------------------------------------------------------------------------------
    def source(self, extra=""):
        total = self.layout()
        o = ['#include "rt.h"', "#pragma clang fp contract(off)",
             "FN float radd_(float a, float b) {\n#pragma clang fp reassociate(on)\nreturn a + b; }",
             "FN float rmul_(float a, float b) {\n#pragma clang fp reassociate(on)\nreturn a * b; }"]
        o += [f"extern const uint8_t {name}[];" for name, _ in self.consts.values()]
        o.append(f"static _Alignas(64) uint8_t M[{total}];")
        o += [f"static int32_t S{i};" for i in range(self.scans)]
        o.append("enum {" + ", ".join(f"B{b.id} = {b.at}" for b in self.bufs) + "};" if self.bufs else "")
        o += self.funcs
        for name, calls in self.entries:
            o.append(f"__attribute__((export_name(\"{name}\"))) void entry_{name}(void) {{\n" + "\n".join(calls) + "\n}")
        o.append("__attribute__((export_name(\"memory_base\"))) int memory_base(void) { return (int)(intptr_t)M; }")
        o.append(extra)
        self.total = total
        return "\n".join(o)
