"""Blind changes to a machine, written so that several can be weighed against each other before one is made.

A design here is flat: int32 [3, 120] = part, orient, material. `ideas` draws possible changes, `carry_out` makes it,
`look` says in a dozen small integers what the change is and what surrounds it, which is all the `hunch` network ever sees.
Nothing here knows what a part is for.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.names import N_PARTS, PART
from ..core.state import Design
from ..core.struct import struct
from ..workshop.designs import settle
from ..workshop.physics import NBR, XYZ

NB = K.N_BLOCKS
SIZE = np.array(K.DESIGN_SHAPE)
STEP = np.array([20, 4, 1])
# what a change does, and how often it comes to mind when nothing has been learned
OPS = dict(grow=.26, part=.12, orient=.11, stuff=.06, drop=.10, copy=.05, swap=.04, recast=.04, shift=.03, wedge=.05, mirror=.03, repeat=.04, strip=.07)
OP = {n: i for i, n in enumerate(OPS)}
MOST = 4                  # changes in one prototype, at most

flat = lambda d: jnp.stack([d.part.reshape(-1), d.orient.reshape(-1), d.mat.reshape(-1)])
unflat = lambda a: Design(*(v.astype(jnp.int32).reshape(K.DESIGN_SHAPE) for v in a))
_pad = lambda x: jnp.concatenate([x, jnp.zeros((1, *x.shape[1:]), x.dtype)])


def _near(full):
    return _pad(full)[jnp.asarray(NBR)]                      # [120, 6]


@struct
class Idea:
    op: jnp.ndarray
    here: jnp.ndarray        # block it starts from
    there: jnp.ndarray       # another block
    side: jnp.ndarray        # of `here`, 0..5
    spot: jnp.ndarray        # where something new would go
    part: jnp.ndarray
    along: jnp.ndarray       # orientation of a new block
    turn: jnp.ndarray        # a random orientation
    mat: jnp.ndarray
    ax: jnp.ndarray
    reach: jnp.ndarray       # [3] 0..2 extent of a copied piece
    coin: jnp.ndarray        # [4]


def _any(key, mask):
    return jnp.argmax(mask * (jax.random.uniform(key, mask.shape) + 1e-3))


def _draw(u, c):
    """Index drawn in proportion to weights whose running sum is c, from one uniform number."""
    return jnp.minimum((c <= u * c[-1] * .999999).sum(), c.shape[0] - 1)


def _pick(u, weights):
    return _draw(u, jnp.cumsum(weights.astype(jnp.float32)))


N_U = 18                  # uniform numbers one idea is made from


def ideas(key, n, a, open_parts, stuff) -> Idea:
    """n possible changes to `a`. open_parts [N_PARTS] bool; stuff [N_PARTS, M] weights for what to make each part of."""
    full = a[0] > 0
    pad = _pad(a[0])
    blocks = jnp.cumsum(full.astype(jnp.float32))
    edge = jnp.cumsum((~full & _near(full).any(-1)).astype(jnp.float32))
    ops, parts, stuffs = jnp.cumsum(jnp.array(list(OPS.values()))), jnp.cumsum(open_parts.astype(jnp.float32)), jnp.cumsum(stuff, 1)

    def one(u):
        op, here, there, part = _draw(u[0], ops), _draw(u[1], blocks), _draw(u[2], blocks), _draw(u[3], parts)
        side, turn, ax = (u[4] * 6).astype(jnp.int32), (u[5] * 6).astype(jnp.int32), (u[6] * 3).astype(jnp.int32)
        beside = jnp.asarray(NBR)[here, side]
        free = (beside < NB) & (pad[beside] == 0)
        spot = jnp.where(free, beside, _draw(u[7], edge))
        # a new block is as often as not in line with the join, and often of its neighbour's stuff
        along = jnp.where(u[8] < .4, side ^ (turn & 1), jnp.where(u[8] < .65, a[1, here], turn))
        p_new = jnp.where((op == OP["grow"]) | (op == OP["part"]), part, a[0, here])
        same = (u[10] < .45) & (stuff[p_new, a[2, here]] > 0) & (op != OP["stuff"]) & (op != OP["recast"])
        mat = jnp.where(same, a[2, here], _draw(u[9], stuffs[p_new]))
        return Idea(op, here, there, side, spot, part, along, turn, mat, ax, (u[11:14] * 3).astype(jnp.int32), u[14:18])
    return jax.vmap(one)(jax.random.uniform(key, (n, N_U)))


def carry_out(i: Idea, a):
    is_ = {n: i.op == j for n, j in OP.items()}
    me, xyz, step, size = jnp.arange(NB), jnp.asarray(XYZ), jnp.asarray(STEP), jnp.asarray(SIZE)
    full, here, ax = a[0] > 0, i.here, i.ax
    s = jnp.where(i.coin[1] < .5, 1, -1)
    # moves are written as "each block now holds what was at src", 120 = nothing
    swap = me.at[here].set(i.there).at[i.there].set(here)
    d, sd = i.turn // 2, 1 - 2 * (i.turn % 2)
    q = xyz[:, d] - sd
    shift = jnp.where((q >= 0) & (q < size[d]), me - sd * step[d], NB)
    # wedge: all beyond a cut moves out by one and the gap is bridged where something was cut through
    q, st = xyz[:, ax] * s, s * step[ax]
    cut = q == q[here]
    room = ~(full & (q == jnp.where(s > 0, size[ax] - 1, 0))).any()
    inner = jnp.where(xyz[:, ax] == jnp.where(s > 0, 0, size[ax] - 1), NB, me - st)
    wedge = jnp.where(room, jnp.where(cut, NB, jnp.where(q > q[here], inner, me)), me)
    seam = is_["wedge"] & room & cut & full & (_pad(full)[inner] | (me == here))
    b = _pad(a.T)[jnp.select([is_["swap"], is_["shift"], is_["wedge"]], [swap, shift, wedge], me)].T
    bridge = jnp.stack([jnp.full(NB, jnp.where(i.coin[2] < .5, PART["beam"], PART["shaft"])), jnp.full(NB, ax * 2), a[2]])
    b = jnp.where(seam, bridge, b)
    # mirror: the other half of what stands on one side of a plane through or beside `here`
    axm = jnp.where(i.coin[2] < .5, 0, 2)
    q = 2 * xyz[here, axm] + jnp.where(i.coin[3] < .5, 0, s) - xyz[:, axm]
    src_m = jnp.where((q >= 0) & (q < size[axm]), me + (q - xyz[:, axm]) * step[axm], NB)
    m = _pad(a.T)[src_m].T
    m = m.at[1].set(jnp.where(m[1] // 2 == axm, m[1] ^ 1, m[1]))
    # repeat: a small piece of the machine set down again next to itself
    lo, hi = xyz[here], xyz[here] + i.reach
    inside = ((xyz >= lo) & (xyz <= hi)).all(-1)
    far = s * jnp.where(i.coin[3] < .7, i.reach[ax] + 1, 1)
    q = xyz[:, ax] - far
    src_r = jnp.where((q >= 0) & (q < size[ax]), me - far * step[ax], NB)
    src_r = jnp.where(_pad(inside)[src_r], src_r, NB)
    more = jnp.where(is_["mirror"], m, _pad(a.T)[src_r].T)
    b = jnp.where((is_["mirror"] | is_["repeat"]) & ~full & (more[0] > 0), more, b)
    # strip: a corner of the thing, or everything of one sort in it, is taken off at a stroke
    b = jnp.where(is_["strip"] & jnp.where(i.coin[2] < .6, inside, full & (a[0] == a[0, here])), 0, b)
    # changes to one block
    at = jnp.where(is_["grow"] | is_["copy"], i.spot, here)
    now = b[:, at]
    new = jnp.select([is_["grow"], is_["copy"], is_["part"], is_["orient"], is_["stuff"], is_["drop"], is_["wedge"] & room],
                     [jnp.stack([i.part, i.along, i.mat]), a[:, here], jnp.stack([i.part, now[1], i.mat]), now.at[1].set(i.turn),
                      now.at[2].set(i.mat), jnp.zeros(3, a.dtype),
                      jnp.stack([i.part, jnp.where(i.coin[0] < .7, ax * 2 + (i.turn & 1), i.turn), a[2, here]])], now)
    b = b.at[:, at].set(new)
    b = b.at[2].set(jnp.where(is_["recast"] & full & (a[2] == a[2, here]), i.mat, b[2]))
    return jnp.where((b[0] > 0).any(), b, a)


# how many values each looked-at number can take
LOOKS = dict(op=len(OPS), part=N_PARTS, host=N_PARTS, joint=N_PARTS * N_PARTS * 3, beyond=N_PARTS, under=N_PARTS, lie=3, low=2, fits=2,
             size=5, aim=9, was=N_PARTS, idle=2)


def look(i: Idea, a, fits, aim, moves):
    """[13] int32, in the order of LOOKS: the change and its surroundings. moves [120] bool: went round when last tried."""
    grow, copy = i.op == OP["grow"], i.op == OP["copy"]
    single = grow | copy | (i.op == OP["part"]) | (i.op == OP["orient"]) | (i.op == OP["stuff"])
    P = _pad(a[0])
    at = jnp.where(grow | copy, i.spot, i.here)
    part = jnp.where(grow | (i.op == OP["part"]), i.part, a[0, i.here])
    lie = jnp.where(grow, i.along, jnp.where(i.op == OP["orient"], i.turn, a[1, i.here]))
    mat = jnp.where(grow | (i.op == OP["part"]) | (i.op == OP["stuff"]), i.mat, a[2, i.here])
    nb = jnp.asarray(NBR)[at]
    # the neighbour in line with the part, on either side, tells most about what it would do
    ahead, behind = P[nb[lie]], P[nb[lie ^ 1]]
    line = jnp.where(ahead > 0, ahead, behind)
    across = jnp.where(jnp.arange(6) // 2 == lie // 2, 0, P[nb])
    beside = across[jnp.argmax(across > 0)]
    host = jnp.where(grow, a[0, i.here], jnp.where(line > 0, line, beside))
    rel = jnp.where(line == host, 0, jnp.where(beside == host, 1, 2))
    other = jnp.where(line > 0, beside, 0)
    joint = jnp.where(single | (i.op == OP["drop"]) | (i.op == OP["strip"]), (part * N_PARTS + host) * 3 + rel, 0)
    n = (a[0] > 0).sum()
    return jnp.stack([i.op, part, host, joint, other, P[nb[3]], lie // 2, jnp.asarray(XYZ)[at, 1] == 0, fits[part, mat],
                      jnp.searchsorted(jnp.array([3, 7, 13, 22]), n), aim, a[0, i.here], ~moves[i.here]]).astype(jnp.int32)


def grow_seed(key, open_parts, stuff):
    """Two or three blocks, one on the other or side by side, as often as not laid so that they fit together."""
    k = jax.random.split(key, 9)
    fit = jax.random.uniform(k[8], (3,))
    u = jax.random.uniform(k[0], (8,))
    ground = jnp.asarray(XYZ)[:, 1] == 0
    full = jnp.zeros(NB, bool).at[_any(k[1], ground)].set(True)
    n = 2 + (u[7] < .6)
    a = jnp.zeros((3, NB), jnp.int32)
    spots = [jnp.argmax(full)]
    for j in (1, 2):
        spots.append(_any(k[1 + j], ~full & _near(full).any(-1)))
        full = full.at[spots[-1]].set(True)
    for j, s in enumerate(spots):
        p = _pick(u[j], open_parts.astype(jnp.float32))
        turn = jax.random.randint(k[4 + j], (), 0, 6)
        if j:                                                 # in line with the join, or lying as the block beside it lies: see `ideas`
            by = jnp.asarray(NBR)[s]
            side = jnp.argmax((by[:, None] == jnp.stack(spots[:j])).any(1))
            turn = jnp.where(fit[j] < .4, side ^ (turn & 1), jnp.where(fit[j] < .65, a[1, by[side]], turn))
        b = jnp.stack([p, turn, _pick(u[3 + j], stuff[p])])
        a = a.at[:, s].set(jnp.where(j < n, b, 0).astype(jnp.int32))
    return a


def fallen(a):
    """What stands after everything without a footing has dropped off."""
    b = flat(settle(unflat(a)))
    return jnp.where((b[0] > 0).any(), b, a)


def in_local_stuff(key, a, avail, stuff):
    """Every block whose material is not to be had here is made of something that is. -> (design, changed)"""
    lack = (a[0] > 0) & ~avail[a[2]]
    z = jnp.log(stuff + 1e-9) + jax.random.gumbel(key, (stuff.shape[1],))
    sub = jnp.argmax(z, 1)                                   # [N_PARTS] the same answer for every block of one kind
    return a.at[2].set(jnp.where(lack, sub[a[0]], a[2])), lack.any()
