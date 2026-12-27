"""A feeling for what is worth trying, learned from every prototype anybody ever tested.

A small network looks at one change (which part goes where, beside what, lying how) and guesses how much the prototype
will gain on what stood in the yard before (0 nothing .. 1 a new sort of thing). It starts knowing nothing, sees only
`edits.look`, and learns from a memory of past trials with a few Adam steps a week.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..core.det import segsum
from .edits import LOOKS

HID = 24
SEEN = 2048               # trials kept in memory
BATCH = 64
RATE = .015
_N = np.array(list(LOOKS.values()))
_OFF = np.concatenate([[0], np.cumsum(_N)[:-1]])
_WIDE = 3                 # the `joint` table feeds the answer directly; it is too big and sparse for the hidden layer
_DEEP = np.array([i for i in range(len(_N)) if i != _WIDE])


def fresh(key):
    n = int(_N.sum())
    k = jax.random.split(key, 2)
    net = {"embed": .1 * jax.random.normal(k[0], (n, HID)), "table": jnp.zeros(n), "out": .1 * jax.random.normal(k[1], (HID,)), "bias": jnp.float32(-3.)}
    zero = jax.tree.map(jnp.zeros_like, net)
    return {"net": net, "m": zero, "v": zero, "t": jnp.int32(0), "looks": jnp.zeros((SEEN, len(_N)), jnp.int16),
            "gain": jnp.zeros(SEEN, jnp.float32), "n": jnp.int32(0)}


def odds(net, looks):
    """[...] logit that a change with these looks [..., 13] pays off."""
    i = looks.astype(jnp.int32) + jnp.asarray(_OFF)
    h = net["embed"][i[..., jnp.asarray(_DEEP)]].sum(-2)
    return net["bias"] + net["table"][i].sum(-1) + (jnp.maximum(h, 0) @ net["out"])


def _slope(net, i, y):
    """Slope of the mean surprise (plus a little for size) by every number of the net. Written out rather than left to `jax.grad`:
    the gradient of a lookup is a float scatter-add, which a GPU does in any order; `segsum` does not mind."""
    b, d = i.shape[0], i[:, jnp.asarray(_DEEP)]
    h = net["embed"][d].sum(1)
    z = net["bias"] + net["table"][i].sum(1) + jnp.maximum(h, 0) @ net["out"]
    e = (jax.nn.sigmoid(z) - y) / b
    back = e[:, None] * (h > 0) * net["out"]                                          # [batch, HID]
    n = net["table"].shape[0]
    cells = d[..., None] * HID + jnp.arange(HID)
    g = {"embed": segsum(jnp.broadcast_to(back[:, None], cells.shape).reshape(-1), cells.reshape(-1), n * HID, 1e-8).reshape(n, HID),
         "table": segsum(jnp.broadcast_to(e[:, None], i.shape).reshape(-1), i.reshape(-1), n, 1e-8), "out": e @ jnp.maximum(h, 0), "bias": e.sum()}
    return jax.tree.map(lambda g, v: g + 2e-5 * v, g, net)


def remember(st, looks, gain, valid):
    """Put trials [n] into the ring; those not `valid` are skipped."""
    at = jnp.where(valid, (st["n"] + jnp.cumsum(valid) - 1) % SEEN, SEEN)
    return {**st, "looks": st["looks"].at[at].set(looks.astype(jnp.int16), mode="drop"),
            "gain": st["gain"].at[at].set(gain, mode="drop"), "n": st["n"] + valid.sum()}


def study(st, key, rounds=4):
    """A few steps of Adam on trials drawn from memory; half of each draw is from the latest quarter."""
    n = jnp.minimum(st["n"], SEEN)
    def one(st, k):
        u = jax.random.uniform(k, (BATCH,))
        i = (u * jnp.where(jnp.arange(BATCH) % 2 == 0, n, jnp.maximum(n // 4, 1))).astype(jnp.int32)
        i = (st["n"] - 1 - i) % SEEN
        g = _slope(st["net"], st["looks"][i].astype(jnp.int32) + jnp.asarray(_OFF), st["gain"][i])
        t = st["t"] + 1
        m = jax.tree.map(lambda a, b: .9 * a + .1 * b, st["m"], g)
        v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, st["v"], g)
        c1, c2 = 1 - .9 ** t.astype(jnp.float32), 1 - .999 ** t.astype(jnp.float32)
        net = jax.tree.map(lambda p, a, b: p - RATE * (a / c1) / (jnp.sqrt(b / c2) + 1e-6), st["net"], m, v)
        on = n >= BATCH
        keep = lambda x, y: jax.tree.map(lambda p, q: jnp.where(on, p, q), x, y)
        return {**st, "net": keep(net, st["net"]), "m": keep(m, st["m"]), "v": keep(v, st["v"]), "t": st["t"] + on}, None
    return jax.lax.scan(one, st, jax.random.split(key, rounds))[0]
