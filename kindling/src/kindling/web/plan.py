"""Which values get memory, and which computations share a loop.

Works backwards from the results. A value read at the same index by one loop is computed inside that loop and never
stored. A value read at other indices is stored, unless recomputing it costs less than storing it. Correctness does not
rest on these choices: `emit` computes any unstored value wherever it is read.
"""
import numpy as np

# loops of their own; their results are always stored
ROOTS = {"concat", "pad", "scatter", "dus", "cum", "argbest", "dot", "sort", "top_k", "window", "cond", "while", "scan"}
CONTROL = {"cond", "while", "scan"}
FREE = {"broadcast", "transpose", "rev", "slice", "iota", "reshape"}
COST = {"exp": 8, "log": 8, "exp2": 8, "log2": 8, "expm1": 9, "log1p": 9, "sin": 9, "cos": 9, "tan": 18, "tanh": 9,
        "logistic": 9, "asin": 9, "acos": 9, "atan": 9, "atan2": 12, "pow": 20, "div": 2, "rem": 4, "threefry2x32": 40,
        "sqrt": 3, "gather": 2, "dslice": 1, "convert": .5, "not": .5, "cbrt": 25, "erf": 25, "polynomial": 4}
MAX_NODES = 220


def split_reshape(a, b):
    """Pair up dimension groups of two shapes with equal products: [([dims of a], [dims of b])]."""
    out, i, j = [], 0, 0
    while i < len(a) or j < len(b):
        ga, gb = [], []
        pa = pb = 1
        if i < len(a):
            ga.append(i); pa *= a[i]; i += 1
        if j < len(b):
            gb.append(j); pb *= b[j]; j += 1
        while pa != pb or (pa == 0):
            if pa < pb and i < len(a):
                ga.append(i); pa *= a[i]; i += 1
            elif j < len(b):
                gb.append(j); pb *= b[j]; j += 1
            elif i < len(a):
                ga.append(i); pa *= a[i]; i += 1
            else:
                break
        out.append((ga, gb))
    return out


def easy_reshape(v, w):
    """Can an index into w (reshaped v) be turned into an index into v without division?"""
    return all(sum(v.shape[d] != 1 for d in ga) <= 1 for ga, _ in split_reshape(v.shape, w.shape))


class Group:
    __slots__ = ("op", "shape", "store", "reduce", "node", "pos", "n", "touch", "name")

    def __init__(self, op, shape, pos, node=None):
        self.op, self.shape, self.pos, self.node = op, tuple(shape), pos, node
        self.store, self.reduce, self.n, self.touch, self.name = [], [], 0, set(), None


class Reader:
    """One place that reads a value. map: for each of its dimensions the loop it follows, None (fixed) or ("*", depth)."""
    __slots__ = ("g", "map", "mem", "debt")

    def __init__(self, g, map, mem=False, debt=0.):
        self.g, self.map, self.mem, self.debt = g, tuple(map), mem, debt

    def evals(self):
        d = -1
        for m in self.map:
            if m is not None:
                d = max(d, m if isinstance(m, int) else m[1])
        return int(np.prod(self.g.shape[:d + 1], dtype=np.int64))

    def key(self):
        return id(self.g), self.map, self.mem


END = Group("end", (), 1 << 60)


def follows(shape, r):
    """Reads element [i, j, ..] in iteration (i, j, ..) of a loop over exactly this shape."""
    return not r.mem and r.g.op == "loop" and r.g.shape == shape and all(s == 1 or m == k for k, (s, m) in enumerate(zip(shape, r.map)))


class Plan:
    def __init__(self, body):
        self.body, self.stored, self.alias, self.groups = body, set(), {}, []
        self.readers, self.leaf = {}, {}
        for n in body.nodes:                              # what each value is made from, a few names deep
            f = set()
            for v in n.ins:
                if v.const is None and v.size > 1:
                    f |= self.leaf.get(v.n, {v.n})
            for v in n.outs:
                self.leaf[v.n] = {v.n} if n.op in ROOTS or n.op == "reduce" or not f or len(f) > 12 else f
        for v in body.outs:
            self.read(v, Reader(END, (None,) * len(v.shape), True))
        for n in reversed(body.nodes):
            self.place(n)
        for v in body.ins:
            self.stored.add(v.n)
        self.groups.reverse()

    def read(self, v, r):
        if v.const is not None:
            return
        self.readers.setdefault(v.n, {}).setdefault(r.key(), r)

    def new(self, op, shape, node=None):
        g = Group(op, shape, -len(self.groups), node)
        self.groups.append(g)
        return g

    def join(self, shape, bound, node, like=None):
        """An existing loop over this shape that may also compute node; it must run no later than `bound`."""
        if like is not None and like.n < MAX_NODES:
            return like
        want = set().union(*(self.leaves(v) for v in node.ins))
        best, score = None, 0
        for g in reversed(self.groups[-60:]) if shape else reversed(self.groups[-400:]):
            if g.op != "loop" or g.shape != shape or g.pos > bound or g.n >= MAX_NODES:
                continue
            s = len(want & g.touch) + (not shape)
            if s > score:
                best, score = g, s
        return best

    def leaves(self, v):
        return self.leaf.get(v.n, {v.n}) if v.const is None else set()

    # ------------------------------------------------------------------------------------------------------------------
    def place(self, n):
        outs = n.outs
        rs = {}
        for v in outs:
            for k, r in self.readers.get(v.n, {}).items():
                rs.setdefault((k, v.n), (v, r))
        rs = [x for x in rs.values()]
        if not rs:
            return
        if n.op in ROOTS:
            return self.root(n, rs)
        bound = min(r.g.pos for _, r in rs)
        if n.op == "reduce":
            v = n.ins[0]
            g = self.join(v.shape, bound - 1, n) if self._suffix(n) else None
            g = g or self.new("loop", v.shape)
            g.reduce.append(n)
            g.n += 2
            g.touch |= self.leaves(v)
            self.stored.add(outs[0].n)
            self.read(v, Reader(g, range(len(v.shape))))
            return
        w = outs[0]
        cost = 0 if n.op in FREE else COST.get(n.op, 1)
        if n.op == "reshape" and not easy_reshape(n.ins[0], w):
            return self.view(n, rs)
        mem = any(r.mem for _, r in rs)
        if n.op == "reshape" and mem:
            return self.view(n, rs)
        groups = {id(r.g) for _, r in rs}
        if not mem:
            if len(groups) == 1 and all(follows(w.shape, r) for _, r in rs):
                g = rs[0][1].g
                g.n += 1
                return self.operands(n, [Reader(g, range(len(w.shape)), debt=max(r.debt for _, r in rs))])
            if n.op in FREE:
                return self.operands(n, [r for _, r in rs])
            seen = {}
            for _, r in rs:
                seen[r.key()] = r
            total = sum(r.evals() for r in seen.values())
            debt = max(r.debt for r in seen.values())
            extra = (total / max(w.size, 1) - 1) * (cost + debt)
            if extra <= (2.1 if len(groups) <= 3 else .5) and all(r.g.n < MAX_NODES for r in seen.values()):
                for r in seen.values():
                    r.g.n += 1
                up = [Reader(r.g, r.map, debt=(debt + cost) if total > w.size else r.debt) for r in seen.values()]
                return self.operands(n, up)
        # stored
        first = [r for _, r in rs if r.g.pos == bound]
        like = first[0].g if all(follows(w.shape, r) for r in first) else None
        g = self.join(w.shape, bound if like else bound - 1, n, like) or self.new("loop", w.shape)
        g.n += 1
        for v in outs:
            if v.n in self.readers:
                self.stored.add(v.n)
                g.store.append(v)
        self.operands(n, [Reader(g, range(len(w.shape)))])

    def _suffix(self, n):
        v, ax = n.ins[0], n.p["axes"]
        kept = [d for d in range(len(v.shape)) if d not in ax and v.shape[d] != 1]
        red = [d for d in ax if v.shape[d] != 1]
        return not kept or not red or max(kept) < min(red)

    def view(self, n, rs):
        """A reshape that only relabels memory."""
        v = n.ins[0]
        self.alias[n.outs[0].n] = v
        self.stored.add(n.outs[0].n)
        for _, r in rs:
            if follows(n.outs[0].shape, r) and v.const is None:
                r.g.touch |= self.leaves(v)
            self.read(v, Reader(r.g, (("*", 0),) * len(v.shape), True))

    def root(self, n, rs):
        w = n.outs[0] if n.outs else None
        if n.op == "concat" and not any(r.mem for _, r in rs):
            d = n.p["dim"]
            if all(r.map[d] is None for _, r in rs):
                return self.operands(n, [r for _, r in rs])
        shape = {"scatter": lambda: n.ins[2].shape, "dus": lambda: n.ins[1].shape, "reduce": lambda: n.ins[0].shape,
                 "sort": lambda: n.ins[0].shape, "top_k": lambda: n.ins[0].shape, "argbest": lambda: n.ins[0].shape}.get(
                     n.op, lambda: w.shape if w is not None else ())()
        g = self.new(n.op, shape, n)
        for v in n.outs:
            self.stored.add(v.n)
        op, ins = n.op, n.ins
        any_ = lambda v: Reader(g, [("*", len(g.shape) - 1)] * len(v.shape))
        if op in CONTROL:
            for v in ins:
                self.read(v, Reader(g, (None,) * len(v.shape), True))
        elif op == "scatter":
            v, i, u = ins
            if v.const is None:
                self.read(v, Reader(g, (None,) * len(v.shape), True))
            batch = [d for d in range(len(u.shape)) if d not in n.p["window"]]
            self.read(i, Reader(g, [*batch, FIXED]))
            self.read(u, Reader(g, range(len(u.shape))))
        elif op == "dus":
            if ins[0].const is None:
                self.read(ins[0], Reader(g, (None,) * len(ins[0].shape), True))
            self.read(ins[1], Reader(g, range(len(g.shape))))
            for s in ins[2:]:
                self.read(s, Reader(g, ()))
        elif op == "concat":
            for v in ins:
                # each part has its own loops, as long as the part
                self.read(v, PartReader(g, v))
        elif op in ("cum", "argbest"):
            self.read(ins[0], Reader(g, range(len(g.shape))))
        elif op == "dot":
            a, b = ins
            n_all = w.size * int(np.prod([a.shape[d] for d in n.p["lc"]], dtype=np.int64))
            for v in (a, b):
                self.read(v, FlatReader(g, v, n_all))
        else:
            for v in ins:
                self.read(v, any_(v) if v.shape else Reader(g, ()))

    # how an operation's operands are indexed, given how its result is ------------------------------------------------------
    def operands(self, n, rs):
        w = n.outs[0]
        for r in rs:
            for v in n.ins:
                r.g.touch |= self.leaves(v)
            for v, m in self.maps(n, w, r.map):
                if isinstance(r, (PartReader, FlatReader)):
                    self.read(v, FlatReader(r.g, v, r.total, r.debt, m))
                else:
                    self.read(v, Reader(r.g, m, debt=r.debt))

    @staticmethod
    def maps(n, w, m):
        op, p = n.op, n.p
        if op == "broadcast":
            v = n.ins[0]
            return [(v, [None if v.shape[k] == 1 else m[d] for k, d in enumerate(p["dims"])])]
        if op == "transpose":
            r = [None] * len(m)
            for k, d in enumerate(p["perm"]):
                r[d] = m[k]
            return [(n.ins[0], r)]
        if op == "iota":
            return []
        if op in ("slice", "rev"):
            v = n.ins[0]
            if op == "slice":
                same = [a == 0 and s == 1 and v.shape[d] == w.shape[d] for d, (a, s) in enumerate(zip(p["start"], p["step"]))]
            else:
                same = [d not in p["dims"] for d in range(len(m))]
            return [(v, [FIXED if w.shape[d] == 1 and v.shape[d] > 1 else x if s else star(_depth(x), op, x, p["start"][d] if op == "slice" else -1, p["step"][d] if op == "slice" else v.shape[d])
                         for d, (x, s) in enumerate(zip(m, same))])]
        if op == "reshape":
            v = n.ins[0]
            r = [None] * len(v.shape)
            for ga, gb in split_reshape(v.shape, w.shape):
                real = [d for d in ga if v.shape[d] != 1]
                src = [m[d] for d in gb if w.shape[d] != 1]
                if real:
                    r[real[0]] = src[0] if len(src) == 1 else star(max([-1] + [_depth(s) for s in src]), w.shape, gb[0], *src)
            return [(v, r)]
        if op == "concat":
            return [(v, [m[d] if d != p["dim"] else (None if v.shape[d] == 1 else FIXED) for d in range(len(m))]) for v in n.ins]
        if op == "gather":
            v, i = n.ins
            batch = [m[d] for d in range(len(m)) if d not in p["offset"]]
            deep = max([-1] + [_depth(b) for b in batch])
            window = [d for d in range(len(v.shape)) if d not in p["collapsed"] and d not in p["obatch"]]
            r = [star(deep, i.n, d, *batch) if d in p["map"] else None for d in range(len(v.shape))]
            for d, o in zip(window, p["offset"]):
                if d not in p["map"]:
                    r[d] = m[o]
                else:
                    r[d] = star(max(_depth(m[o]), deep), i.n, d, m[o], *batch)
            for d, k in zip(p["obatch"], p["ibatch"]):
                r[d] = batch[k]
            return [(v, r), (i, [*batch, None if i.shape[-1] == 1 else FIXED])]
        if op == "dslice":
            v = n.ins[0]
            return [(v, [star(_depth(x), v.n, w.n, x) for x in m]), *((s, ()) for s in n.ins[1:])]
        # elementwise
        out = []
        for v in n.ins:
            k = len(m) - len(v.shape)
            out.append((v, [None if s == 1 and w.shape[k + d] != 1 else m[k + d] for d, s in enumerate(v.shape)]))
        return out


FIXED = None
_TAGS = {}


def star(depth, *what):
    """An index that is computed: it moves with loop `depth` at most, and equals another only if `what` does."""
    return "*", depth, _TAGS.setdefault(what, len(_TAGS))


def _depth(x):
    return -1 if x is None else x if isinstance(x, int) else x[1]


class PartReader(Reader):
    """Reads a whole value once, in loops of the value's own shape."""
    __slots__ = ("total",)

    def __init__(self, g, v, debt=0.):
        super().__init__(g, [("*", k) for k in range(len(v.shape))], debt=debt)
        self.total = v.size

    def evals(self):
        return self.total


class FlatReader(Reader):
    __slots__ = ("total",)

    def __init__(self, g, v, total, debt=0., m=None):
        super().__init__(g, m or [("*", 0)] * len(v.shape), debt=debt)
        self.total = total

    def evals(self):
        return self.total
