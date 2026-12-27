"""The compiler from JAX to WebAssembly, checked against JAX itself, in Node.

Ints, bools and random bits must match exactly; floats to a few units in the last place (XLA and we use different
polynomials for exp, sin and the like). Many cases share one module so that the file stays fast.
"""
import json
import shutil
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from kindling.core.grid import make_grid
from kindling.history import store
from kindling.web import build, ir, parity

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")

R = np.random.default_rng(5)
F = jnp.asarray(R.normal(size=(6, 5)).astype(np.float32) * 3)
G = jnp.asarray(R.normal(size=(6, 5)).astype(np.float32))
V = jnp.asarray(R.normal(size=200).astype(np.float32) * 5)
U = jnp.asarray(R.uniform(size=200).astype(np.float32))
I = jnp.asarray(R.integers(-9, 9, 200).astype(np.int32))
J = jnp.asarray(R.integers(-20, 40, 200).astype(np.int32))
W = jnp.asarray(R.integers(0, 2 ** 32, 200, dtype=np.uint32))
B = jnp.asarray(R.uniform(size=200) < .4)
T = jnp.asarray(R.normal(size=(4, 7, 3)).astype(np.float32))
ODD = jnp.asarray([0., -0., 1., -1., np.inf, -np.inf, np.nan, 1e-30, -3.5, 2.5, 1e30, -1e30, .5, 7., 1e9, 3e9, -2e9], jnp.float32)
KEY = jax.random.key(11)

CASES = {}


def case(f):
    CASES[f.__name__] = f
    return f


@case
def arithmetic(F, G, V, U, I, J, W, B, T, X, K):
    return (F + G, F - 2, F * G, F / G, -F, abs(F), jnp.maximum(F, G), jnp.minimum(F, .5), jnp.sign(F), F ** 3, F ** -2,
            jnp.floor(V), jnp.ceil(V), jnp.round(V), jnp.trunc(V), V % 1., V % 3., jnp.fmod(V, 1.7), jnp.clip(V, -1, 2),
            jnp.sqrt(U), 1 / jnp.sqrt(U + .1), lax.round(V, lax.RoundingMethod.AWAY_FROM_ZERO), V // 1.5)


@case
def functions(F, G, V, U, I, J, W, B, T, X, K):
    p = U + 1e-3
    return (jnp.exp(V), jnp.log(p), jnp.sin(V), jnp.cos(V), jnp.tan(V), jnp.tanh(V), jax.nn.sigmoid(V), jnp.arcsin(U), jnp.arccos(U),
            jnp.arctan(V), jnp.arctan2(V, U - .5), jnp.log1p(V + 25), jnp.log1p(U * 1e-3), jnp.expm1(V * .1), jnp.log2(p), jnp.exp2(V),
            p ** 2.3, p ** -.7, p ** .5, jnp.sinh(V), jnp.cosh(V), jnp.cbrt(V), jnp.arcsinh(V), jnp.arccosh(1 + p), jnp.arctanh(U * .9),
            lax.erf_inv(2 * U - 1), lax.erf(V * .3), jnp.polyval(jnp.asarray([.1, -2., 3.]), V), jnp.hypot(V, U), jnp.sin(V * 1e4))


@case
def odd_floats(F, G, V, U, I, J, W, B, T, X, K):
    return (jnp.sqrt(X), jnp.exp(X), jnp.log(X), jnp.tanh(X), X.astype(jnp.int32), X.astype(jnp.uint32), jnp.isfinite(X), jnp.isnan(X),
            jnp.maximum(X, 0), jnp.minimum(X, 0), X > 0, X == X, jnp.sign(X), jnp.arctan(X), X ** 2., X ** .5, jnp.abs(X) ** 1.5, X ** 1.5,
            jnp.nan_to_num(X), jnp.argsort(X), jnp.sort(X), X.max(), jnp.argmax(X), jnp.nanmin(X), jnp.round(X), jnp.arctan2(X, -X),
            jnp.sin(X[:4]), jnp.logaddexp(X[:4], 1.), X.astype(bool), lax.bitcast_convert_type(X, jnp.int32))


@case
def integers(F, G, V, U, I, J, W, B, T, X, K):
    return (I + J, I * J, I // 3, I % 3, J // I, J % I, lax.div(J, I), lax.rem(J, I), I & J, I | J, I ^ J, ~I, -I, abs(I), I << 2, I >> 1,
            W >> 7, W << 5, W ^ (W >> 13), W * jnp.uint32(2654435761), W // 7, W % 11, W >> (I & 31).astype(jnp.uint32), W << jnp.uint32(40),
            lax.population_count(W), lax.clz(W), W.astype(jnp.int32), I.astype(jnp.uint32), I.astype(jnp.float32), W.astype(jnp.float32),
            jnp.sign(I), jnp.maximum(I, J), jnp.clip(I, 0, 5), I > J, ~B, B & (I > 0), B ^ (J > 3), B.astype(jnp.int32), (I * 7).astype(jnp.uint8),
            (I * 7).astype(jnp.int16), lax.shift_right_logical(I, 3), I ** 3)


@case
def shapes(F, G, V, U, I, J, W, B, T, X, K):
    return (F.T, F[::-1], F[1:4, ::2], F.reshape(3, 10), F.reshape(2, 3, 5).sum(1), T.transpose(2, 0, 1), jnp.broadcast_to(F[0], (3, 5)),
            jnp.concatenate([F, G * 2, F[:1]]), jnp.stack([F, G], 1), jnp.stack([V, U, V * U], -1), jnp.pad(F, ((1, 2), (0, 3)), constant_values=7.),
            lax.pad(F, 0., ((1, 1, 1), (-1, 0, 0))), jnp.tile(F, (2, 3)), jnp.repeat(F, 2, 1), jnp.roll(F, 2, 1), F[:, None] + G[None],
            jnp.arange(12).reshape(3, 4) * 2, F[2], F[:, 1:2], jnp.flip(T, (0, 2)), jnp.ravel(T) * 2, T.reshape(-1, 3)[:, 1], jnp.split(V, 4)[2],
            jnp.eye(4), jnp.tri(4), jnp.diag(F[:5, :5]), jnp.moveaxis(T, 0, -1).reshape(21, 4), jnp.where(F > 0, F, G.T.reshape(6, 5)))


@case
def reductions(F, G, V, U, I, J, W, B, T, X, K):
    return (F.sum(), F.sum(0), F.sum(1), T.sum((0, 2)), T.sum(1), T.max(0), T.min((1, 2)), T.prod(-1), F.mean(1), jnp.argmax(F, 1), jnp.argmin(F, 0),
            jnp.argmax(I), jnp.argmin(I), (F > 0).any(1), (F > 0).all(0), (F > 0).sum(0), I.sum(), I.max(), W.sum(dtype=jnp.uint32),
            jnp.cumsum(I), jnp.cumsum(T, 1), jnp.cumsum(T, 2), jnp.cumprod(F, 1), lax.cummax(V), lax.cummin(I, reverse=True), lax.cumsum(F, 0, reverse=True),
            F.std(), jnp.median(V), jnp.quantile(V, .3), jnp.linalg.norm(T, axis=-1, keepdims=True), jnp.ptp(F), V.argmax(keepdims=True))


@case
def products(F, G, V, U, I, J, W, B, T, X, K):
    return (F @ G.T, F.T @ G, F @ F[0], jnp.einsum("abc,ac->ab", T, T[:, 0]), jnp.einsum("abc,dbc->ad", T, T), jnp.einsum("ab,cb->cab", F, G),
            jnp.dot(V, U), jnp.outer(V[:4], U[:5]), jnp.einsum("abc,abd->acd", T, T), jnp.vdot(I, J), jnp.cross(T[0], T[1]))


@case
def lookups(F, G, V, U, I, J, W, B, T, X, K):
    i = jnp.clip(J, 0, 5)
    return (F[i], F[i, 2], F[i, i % 5], V[J], V[jnp.clip(J, 0)], V.at[J].get(mode="fill", fill_value=-1.), I.at[J * 9].get(mode="fill"),
            jnp.take_along_axis(F, jnp.argsort(F, 1), 1), jnp.take_along_axis(T, i[:4, None, None] % 7, 1), T[:, i[:9]], T[i[:3] % 4, :, i[:3] % 3],
            T[1:3, i[:4]], lax.dynamic_slice(F, (I[0], I[1]), (2, 3)), lax.dynamic_slice_in_dim(V, J[3], 20), V[J[:12].reshape(3, 4)],
            jnp.choose(i[:10] % 3, [V[:10], U[:10], V[10:20]], mode="clip"), jnp.select([V > 1, V < -1], [V, -V], 0.), F[I[2]], B[i], jnp.take(F, i[:7], axis=1, mode="clip"))


@case
def updates(F, G, V, U, I, J, W, B, T, X, K):
    z = jnp.zeros(12, jnp.int32)
    return (V.at[3].set(0.), V.at[J].set(9., mode="drop"), z.at[J].add(1, mode="drop"), z.at[I].add(I), z.at[J].max(J, mode="drop"), z.at[J].min(I, mode="drop"),
            F.at[jnp.asarray([4, 1])].set(G[:2]), F.at[:, 2].set(G[:, 0]), F.at[1:3, 1:4].add(G[1:3, 1:4]), F.at[jnp.asarray([0, 3]), jnp.asarray([1, 4])].mul(3.),
            lax.dynamic_update_slice(F, G[:2, :2], (I[1], I[2])), jax.ops.segment_sum(I, jnp.clip(J, 0, 11), 12), jax.ops.segment_max(V, jnp.clip(J, 0, 11), 12),
            z.at[jnp.asarray([20, 2])].set(5, mode="clip"), jnp.zeros((6, 4)).at[jnp.arange(6), jnp.arange(6) % 4].set(F[:, 0]), F.at[I[5]].set(1.),
            jnp.zeros((3, 5), bool).at[1].set(F[0] > 0), jnp.zeros(8).at[jnp.asarray([1, 1, 2])].max(jnp.asarray([3., 5., 1.])))


@case
def sorting(F, G, V, U, I, J, W, B, T, X, K):
    return (jnp.sort(V), jnp.argsort(V), jnp.argsort(I, stable=True), jnp.argsort(-V, stable=True), jnp.sort(F, 0), jnp.argsort(F, 0), jnp.argsort(F, 1),
            jnp.argsort(~B, stable=True), jnp.sort(W), jnp.lexsort((V, I)), lax.sort((I, J, V), num_keys=2), lax.top_k(V, 7), lax.top_k(F, 3), lax.top_k(I, 9),
            jnp.sort(T, 1), jnp.sort(V, descending=True), jnp.searchsorted(jnp.sort(V), U), jnp.nonzero(B, size=30, fill_value=-1)[0],
            jnp.unique(I, size=20, fill_value=99), jnp.argsort(jnp.concatenate([I] * 9)), jnp.where(B, size=5))


@case
def control(F, G, V, U, I, J, W, B, T, X, K):
    def body(c):
        i, a, b = c
        return i + 1, b, a + b * .5                 # carries that trade places
    fib = lax.while_loop(lambda c: c[0] < 7, body, (0, V[:5], U[:5]))
    s = lax.scan(lambda c, x: (c * .5 + x[0], (c.sum(), x[1])), jnp.zeros(5), (F, G))
    r = lax.scan(lambda c, x: (c + x, c), 0., V[:9], reverse=True)
    m = lax.map(lambda x: jnp.sort(x)[1:3] * x.sum(), F)
    up = lax.fori_loop(0, 6, lambda i, a: a.at[i, (i * 2) % 5].add(i), F)
    c = lax.cond(I[0] > 0, lambda a: a + 1, lambda a: a, F), lax.cond(I[0] <= 0, lambda a, b: (a + 1, b), lambda a, b: (a, b * 2), F, G)
    w = lax.switch(jnp.clip(I[3], 0, 2), [lambda a: a, lambda a: a * 2, lambda a: a[::-1]], V)
    vm = jax.vmap(lambda n, x: lax.while_loop(lambda c: c[0] < n, lambda c: (c[0] + 1, c[1] * 1.5), (0, x))[1])(I[:20], V[:20])
    vc = jax.vmap(lambda p, x: lax.cond(p, lambda x: x * 2, lambda x: x - 1, x))(B, V)
    nest = lax.scan(lambda c, x: (lax.fori_loop(0, 3, lambda i, a: a * .9 + x, c), lax.cond(x > 0, lambda: x, lambda: 0.)), V[:4], V[:6])
    early = lax.while_loop(lambda c: (c[1] > .1) & (c[0] < 50), lambda c: (c[0] + 1, c[1] * .7, c[2].at[c[0]].set(c[1])), (0, 1., jnp.zeros(50)))
    # results nobody reads are dropped, but not what the ones that are read depend on
    part = lax.while_loop(lambda c: c[0] < 5, lambda c: (c[0] + 1, c[1] * .5 + c[2], c[2] + 1, c[3] * c[1]), (0, V, U, V))[1]
    last = lax.fori_loop(0, 5, lambda i, c: (c[0] + c[2], c[1] * 2, c[2] * .5), (V, U, U))[0]
    bits = lax.scan(lambda c, x: ((c[0] + x, c[1] * .5, c[2] + c[0]), (c[0], c[1])), (0., 1., 2.), V[:6])[1][1]
    return fib, s, r, m, up, c, w, vm, vc, nest, early, part, last, bits


@case
def short_cuts(F, G, V, U, I, J, W, B, T, X, K):
    """Rules with a quicker way for some shapes and numbers."""
    p, big = U * 5 + 1e-3, jnp.outer(V, U[:40])
    flags = big[:, :30] > 1
    ties = jnp.round(big)
    odd = jnp.where(big > 9, jnp.nan, ties)
    return ([p ** c for c in (1.5, -1.5, .25, .75, 1.3, 3.7, -2.2, 4.5)], [jnp.abs(X) ** c for c in (1.3, 3.7, -2.2)], flags.astype(jnp.float32).T @ big[:, :20],
            (flags * big[:, :1]).T @ big[:, :20], lax.top_k(big, 3), lax.top_k(ties, 16), lax.top_k(odd, 5), jnp.argmax(ties, 1), jnp.argmin(odd, 1), jnp.argmax(odd, 0))


@case
def randoms(F, G, V, U, I, J, W, B, T, X, K):
    k = jax.random.split(K, 5)
    f = jax.random.fold_in(K, I[0])
    many = jax.vmap(lambda i: jax.random.fold_in(K, i))(jnp.arange(6))
    loop = lax.scan(lambda k, _: (jax.random.split(k)[0], jax.random.uniform(k, (2,))), K, None, length=4)
    pick = lax.cond(I[1] > 0, lambda: k[1], lambda: k[2])
    return (jax.random.key_data(k), k[3], f, many, loop, pick, jax.random.bits(k[0], (3, 5)), jax.random.randint(k[1], (9,), -4, 17), jax.random.permutation(k[2], 40),
            jax.vmap(lambda k: jax.random.randint(k, (), 0, 100))(many), jax.random.bernoulli(k[3], .3, (50,)), jax.random.choice(k[4], 9, (5,), replace=False))


@case
def random_floats(F, G, V, U, I, J, W, B, T, X, K):
    k = jax.random.split(K, 9)
    return (jax.random.uniform(k[0], (40,), minval=-2, maxval=5), jax.random.normal(k[1], (7, 9)), jax.random.exponential(k[2], (30,)),
            jax.random.gumbel(k[3], (30,)), jax.random.categorical(k[4], F, axis=1), jax.random.truncated_normal(k[5], -1, 2, (30,)),
            jax.random.laplace(k[6], (30,)), jax.vmap(lambda k: jax.random.normal(k, (3,)))(jax.random.split(k[7], 4)), jax.random.choice(k[8], V, (5,), p=U / U.sum()))


ARGS = (F, G, V, U, I, J, W, B, T, ODD, KEY)
LOOSE = {"functions": 1.5e-5, "odd_floats": 4e-6}


@pytest.mark.parametrize("name", CASES)
def test_matches_jax(name):
    build.compare(CASES[name], *ARGS, rtol=LOOSE.get(name, 3e-6), atol=2e-6)


# ---- modules with state, and what cannot be compiled -------------------------------------------------------------------

def test_unknown_operations_are_listed_at_build_time():
    with pytest.raises(ir.Unsupported) as e:
        ir.read(lambda x: (jnp.linalg.cholesky(x), jnp.fft.fft(x)), jnp.ones((4, 4)))
    assert "cholesky" in str(e.value) and "fft" in str(e.value)


def test_state_advances_like_jax_and_repeats_bit_for_bit(tmp_path):
    def step(s):
        k = jax.random.fold_in(s["key"], s["t"])
        x = s["x"] + .1 * jnp.roll(s["x"], 1) * jax.random.uniform(k, s["x"].shape)
        x = jnp.where(x.sum() > 50, x / 2, x)
        return dict(s, t=s["t"] + 1, x=x, n=s["n"].at[jnp.argsort(x)[:5]].add(1)), x.max()
    s = dict(key=jax.random.PRNGKey(3), t=jnp.int32(0), x=jnp.linspace(0, 1, 64), n=jnp.zeros(64, jnp.int32))
    m = build.WebModule()
    m.state("s", s)
    m.entry("step", step, reads=["s"], writes=["s"], outs="top")
    r = m.build(tmp_path / "s.wasm")["regions"]["s"]
    calls = [dict(set=build.pack(r, s), at=r["start"]), dict(call="step", times=30), dict(get=r["start"], end=r["end"])]
    (a, b), _ = build.node(tmp_path / "s.wasm", calls * 2)
    assert a == b
    f = jax.jit(step)
    for _ in range(30):
        s, _ = f(s)
    got = build.unpack(r, a, s)
    np.testing.assert_allclose(got["x"], s["x"], rtol=1e-4)
    np.testing.assert_array_equal(got["n"], s["n"])
    assert got["t"] == 30


# ---- the built simulation in viewer/sim: tools/build_web_sim.py ----------------------------------------------------------

SIM = parity.ROOT / "viewer/sim"
built = pytest.mark.skipif(not (SIM / "kindling.wasm").exists() or not shutil.which("node"),
                           reason="viewer/sim/kindling.wasm is not built: run tools/build_web_sim.py")
HINT = "\nIf the simulation changed since viewer/sim was built, run tools/build_web_sim.py first."


@built
def test_history_repeats_rewinds_and_branches():
    r = json.loads(parity.node("again", SIM, 4))
    assert r["frames"] == 6 and r["events"] > 0


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    d = tmp_path_factory.mktemp("web")
    return d, *parity.book(SIM, d, 4, 7, dict(type="eruption", cell=1000))


@built
def test_book_matches_python(ran):
    _, want, got = ran
    assert any(e.get("act") for e in want["events"]) and want["cast"] and len(want["designs"]) >= 2
    assert not any("furnace" in d["what"] for d in want["designs"] if d["id"] == 6)
    for k in want:
        assert parity.near(want[k], got[k]), k + HINT


@built
def test_names_and_nearest_places_match_python():
    """Namesakes are too rare to turn up in a short run."""
    from kindling.core.config import Cfg
    from kindling.history import names
    from kindling.history.book import Book
    folk, cfg = float(np.float32(.2)), Cfg(8, 64, 8, 8, 8, 4)

    def twins(make):
        seen = {}
        return next((v, u) for u in range(9999) if (v := seen.setdefault(make(u, folk, 3), u)) != u)
    sites, roots = [[u, c, s] for u, c, s in zip(twins(names.site), (0, 100), (0, 20))], twins(names.people)
    xyz = make_grid(cfg.n_face).xyz
    q = dict(seed=3, folk=folk, sites=sites, cell=100, weeks=[-1, 19, 20], roots=roots, xyz=np.asarray(xyz, float).reshape(-1).tolist())
    got = json.loads(parity.node("names", SIM, json.dumps(q)))
    b = Book(3, cfg)
    for u, c, s in sites:
        b.add_site(u, c, s, folk)
    b.present = {s[0] for s in sites}
    want = dict(sites=[b.site(s[0]) for s in sites], near=[b._near(100, w) for w in q["weeks"]], after=names.site(sites[1][0], folk, 3))
    for i, r in enumerate(roots):
        b._allegiance(np.float32([[i, 0, 50, folk, r, r]]), 13 * i)
    want["peoples"] = [b.peoples[r]["name"] for r in roots]
    assert got == want and len(set(want["sites"])) == len(set(want["peoples"])) == 2 and len(set(want["near"])) == 3


def test_state_drops_numbers_too_small_to_be_normal(tmp_path):
    """XLA counts them as 0; kept, they make every sum they touch slow."""
    m = build.WebModule()
    x = dict(a=jnp.asarray([2e-38, -2e-38, 1., np.inf, np.nan, -0.], jnp.float32), n=jnp.asarray([1, -1]))
    m.state("w", x)
    m.entry("step", lambda w: dict(a=w["a"] * .25, n=w["n"]), reads=["w"], writes=["w"])
    r = m.build(tmp_path / "t.wasm")["regions"]["w"]
    (got,), _ = build.node(tmp_path / "t.wasm", [dict(set=build.pack(r, x), at=r["start"]), dict(call="step"), dict(get=r["start"], end=r["end"])])
    a, n = build.unpack(r, got)
    np.testing.assert_array_equal(a, np.float32([0, 0, .25, np.inf, np.nan, 0]))
    assert list(n) == [1, -1]


@built
def test_plain_words_match_python(tmp_path):
    want, got = parity.words(SIM, tmp_path, jax.random.key(3), 160)
    assert sum("It does nothing" not in x and "It bursts" not in x for x in want["designs"]) > 10 and len(set(want["mats"])) > 30
    for k in want:
        assert want[k] == got[k], [(a, b) for a, b in zip(want[k], got[k]) if a != b][:3]


@built
def test_recording_files_read_like_a_recording(ran):
    d = ran[0]
    m = json.loads((d / "manifest.json").read_text())
    frames = store.read_chunk(d / m["chunks"][0], m["n_frames"], 6 * m["n_face"] ** 2, len(m["fields"]), len(m["site_fields"]), len(m["person_fields"]))
    assert len(frames) == 7 and len(m["summary"]["pop"]) == 7
    assert [int(f[1][:, m["site_fields"].index("pop")].sum()) for f in frames] == m["summary"]["pop"]
    land = store.read_land(d / m["land"][0]["path"])
    h, C = land["height"] + land["fine"] / 256, 6 * m["n_face"] ** 2
    assert h.max() > 0 and all(x["steady"] for x in m["land"])
    # the land file says to 1/256 m, and which way the water goes, what the simulation holds
    lay = json.loads((SIM / "kindling.json").read_text())
    w = parity._tree(lay["regions"]["w"], (d / "world.bin").read_bytes())
    last = store.read_land(d / "land_last.bin")
    real = w["land"]["height"]
    assert np.abs(last["height"] + last["fine"] / 256 - real)[real > 1 / 256].max() <= 1 / 512 + 1e-6
    to = np.where(last["down"] < 4, make_grid(m["n_face"]).nbr[np.arange(C), np.minimum(last["down"], 3)], np.arange(C))
    assert (to[real > 0] == w["land"]["down"][real > 0]).all() and ((last["river"] > 0) & (real > 0)).any()


@built
def test_rivers_are_sized_as_the_recorder_does(ran):
    """What the rivers carry in the long run: the planet's weather run ahead without people."""
    from kindling.core.config import Cfg
    from kindling.history import observe
    d = ran[0]
    lay = json.loads((SIM / "kindling.json").read_text())
    R, cfg = lay["regions"], Cfg(**lay["cfg"])
    w = parity.world(SIM, (d / "world.bin").read_bytes())
    want = np.asarray(jax.jit(lambda w: observe.climate_runoff(w, cfg))(w))
    (got,), _ = build.node(SIM / "kindling.wasm", [dict(set=(d / "world.bin").read_bytes(), at=R["w"]["start"]), dict(call="rain"), dict(get=R["eye"]["start"], end=R["eye"]["end"])])
    got = parity._tree(R["eye"], got)["runoff"]
    # a thousand weeks of weather later the last bits have grown, but not to anything one could see (a river byte is 4.6 %)
    np.testing.assert_allclose(got, want, rtol=2e-2, atol=1e-3 * want.max())

@built
def test_god_actions_match_python(ran):
    d = ran[0]
    lay = json.loads((SIM / "kindling.json").read_text())
    w = parity._tree(lay["regions"]["w"], (d / "world.bin").read_bytes())
    h, s, p = w["land"]["height"], w["sites"], w["ppl"]
    home = int(s["cell"][np.argmax(s["alive"])])
    land, sea = np.flatnonzero(h > 0), int(np.argmin(h))
    far, uids = int(land[len(land) // 3]), [int(u) for u in p["uid"][p["alive"] > 0]]
    machine = parity.working_design(SIM, (d / "world.bin").read_bytes())
    acts = [dict(type="raise", cell=sea, radius_km=100, amount=5000), dict(type="lower", cell=home, amount=6000, radius_km=200),
            dict(type="flood", cell=home, amount=30), dict(type="river", cell=far), dict(type="fault", cell=home),
            dict(type="ore", cell=home, mineral=3), dict(type="climate", sea_m=-300, tilt=50), dict(type="climate", water=.8),
            dict(type="drought", cell=home), dict(type="quake", cell=home, amount=.7), dict(type="eruption", cell=home, amount=.9),
            dict(type="meteor", cell=home, amount=3000), dict(type="meteor", cell=sea, amount=5000), dict(type="plague", cell=home),
            dict(type="protect", cell=home), dict(type="strike", cell=home, amount=1, radius_km=60), dict(type="strike", uid=uids[3]),
            dict(type="river", cell=home, to_cell=sea), dict(type="river", cell=far, to_cell=home), dict(type="climate", sea_m=600), dict(type="gift", cell=home, design=machine),
            dict(type="inspire", cell=home), dict(type="move", uid=uids[2], to_cell=far, party=12),
            dict(type="flood", cell=sea), dict(type="raise", cell=1.5), dict(type="nope")]
    wrong = [(a, x[:5]) for a, x in parity.god(SIM, d, acts) if x]
    assert not wrong, str(wrong) + HINT
    refused = [a["type"] for a, x in zip(acts, json.loads((d / "answers.json").read_text())) if "error" in x]
    assert "gift" not in refused and refused[-3:] == ["flood", "raise", "nope"]
