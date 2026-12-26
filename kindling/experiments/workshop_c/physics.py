"""What a pile of blocks does when water, wind, hands and fire act on it.

Bond-graph view. Everything that turns or slides is grouped into rigid mechanisms with one speed each (gear trains make
the speed of every block a fixed multiple of it). Plumbing is a network of pressures. Fire is a network of temperatures.
A piston or screw appears in two of them at once: turning `W` moves `k*W` litres from its filling side S to its emptying
side D, and the pressure difference pushes back with torque `k*(pS-pD)`. The same line of algebra is a pump, a bellows,
a water-pressure engine or a steam engine depending only on which way the energy happens to flow, and it can neither
gain nor lose any. Mechanisms and pressures are solved together as one symmetric positive system.

Units: kPa and litres/s (their product is W), N m, rad/s, W, deg C, kg.
No code here recognises a machine; every rule is about one block and the block it touches.
"""
import jax
import jax.numpy as jnp
import numpy as np

from kindling.core.det import segsum
from kindling.core.names import P, PART, PROBES
from kindling.core.state import Causes, Design, Mats, Profile
from . import parts as K
from .parts import AREA, BLOCK, SLIDE, STROKE, WEEK

NX, NY, NZ = 6, 5, 4
N = 120
NP = len(PROBES)
N_MECH = 8        # separately driven mechanisms followed per design; further ones stand still
N_FL = 14         # pipes + valves + plumbed vessels followed; further ones are sealed off
N_PD = 4          # pistons + screws followed
N_EL = N_FL + N_PD
N_NODE = N_FL + 2 * N_PD
OUTER = 5
SWEEPS = 2
SPIN_ITERS = 22

_P = np.array(PROBES, np.float32)
VW, VA, TA = _P[:, 0], _P[:, 1], _P[:, 2]
THAW = (TA > 0).astype(np.float32)
VW = VW * THAW
DY = np.array([0, 0, 1, -1, 0, 0])
X, Y, Z = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
RED = ((X + Y + Z) % 2 == 0)[..., None]
IDX = np.arange(N).reshape(NX, NY, NZ)

HAND_F, HAND_V = 190., 1.6     # a person's pull when stalled (N) and hand speed when nothing resists (m/s): 76 W at best
MU = .08                       # greased wooden bearings
K_PISTON = np.pi * .08 ** 2 * STROKE / (2 * np.pi) * 1e3    # litres per rad: 0.16 m bore, 0.3 m stroke
K_SCREW = 1.35
G_BED = 60.                    # litres/s of air through a fire bed per kPa
DRAFT = 6.                     # litres/s a fire draws by itself
AIR_HEAT = 2.55e6              # J released per kg of air burned with, for any fuel, after unburned losses
GAS_CP = 1460.                 # J/K carried off by the smoke of 1 kg of air
SPOUT = .06                    # litres/s of steam per kPa through a pipe end drawn to a spout, as fitted before a paddle
G_BOIL = 500.                  # W/K from a wetted wall into boiling water


def nbr(a, d, fill=0):
    """Value held by the neighbour in direction d (order of names.ORIENTS)."""
    ax = d // 2
    pad = jnp.full_like(jax.lax.slice_in_dim(a, 0, 1, axis=ax), fill)
    n = a.shape[ax]
    if d % 2 == 0:
        return jnp.concatenate([jax.lax.slice_in_dim(a, 1, n, axis=ax), pad], ax)
    return jnp.concatenate([pad, jax.lax.slice_in_dim(a, 0, n - 1, axis=ax)], ax)


def around(a, fill=0):
    """`a` with a one-block margin, so that neighbours are plain slices (much faster inside loops)."""
    return jnp.pad(a, [(1, 1)] * 3 + [(0, 0)] * (a.ndim - 3), constant_values=fill)


def side(ap, d):
    lo = [1, 1, 1]
    lo[d // 2] += 1 - 2 * (d % 2)
    return ap[lo[0]:lo[0] + NX, lo[1]:lo[1] + NY, lo[2]:lo[2] + NZ]


def inner(ap, new):
    return jax.lax.dynamic_update_slice(ap, new, (1,) * 3 + (0,) * (new.ndim - 3))


def reach(solid, start, iters=14):
    """Blocks joined to `start` through solid neighbours."""
    sol = solid.astype(jnp.float32)

    def go(_, ap):
        n = side(ap, 0)
        for d in range(1, 6):
            n = jnp.maximum(n, side(ap, d))
        return inner(ap, jnp.maximum(n, ap[1:-1, 1:-1, 1:-1]) * sol)
    return jax.lax.fori_loop(0, iters, go, around((solid & start) * 1.))[1:-1, 1:-1, 1:-1] > 0


# neighbour cell index by direction; N = outside, N+1 = the ground
NB = np.full((N, 6), N, np.int32)
for _d in range(6):
    for _c, (_x, _y, _z) in enumerate(zip(X.ravel(), Y.ravel(), Z.ravel())):
        q = [_x, _y, _z]
        q[_d // 2] += 1 - 2 * (_d % 2)
        if q[1] < 0:
            NB[_c, _d] = N + 1
        elif all(0 <= v < n for v, n in zip(q, (NX, NY, NZ))):
            NB[_c, _d] = q[0] * 20 + q[1] * 4 + q[2]


def bump(x, centre, width):
    """1 at `centre`, falling off by ratio on both sides: a tool worked far too slow or too fast wastes the power."""
    return jnp.exp(-(jnp.log(jnp.maximum(x, 1e-6) / centre) / width) ** 2 / 2)


def sig(x):
    return jax.nn.sigmoid(x)


def _solve(A, b):
    """Symmetric positive systems A[n,n,...] x = b[n,...] by elimination without pivoting; fixed work."""
    n = A.shape[0]
    rows, rhs, piv = [], [], []
    for _ in range(n):
        p = A[0, 0]
        r, b0 = A[0, 1:], b[0]
        f = r / p
        rows.append(f), rhs.append(b0 / p), piv.append(p)
        A = A[1:, 1:] - f[:, None] * r[None]
        b = b[1:] - f * b0
    x = rhs[-1][None]
    for k in range(n - 2, -1, -1):
        x = jnp.concatenate([(rhs[k] - (rows[k] * x).sum(0))[None], x], 0)
    return x


# ---------------------------------------------------------------------------------------------- what touches what

def _mechanics(ds, pr, g, air):
    """Group moving parts into rigid mechanisms and total up what pushes and what resists each one."""
    part, ori = ds.part, ds.orient
    ax, sgn = ori // 2, 1. - 2. * (ori % 2)
    is_ = lambda n: part == PART[n]
    t = lambda a: jnp.asarray(a)[part]
    mass = pr[..., P["density"]] * t(K.VOL)
    along = lambda d: ax == d // 2

    slider = t(K.SLIDER)
    crank = is_("crank")
    blade = is_("blade")
    # A blade on a shaft is a round saw, otherwise a drawn one.
    disc = jnp.zeros_like(blade)
    for d in range(6):
        disc |= along(d) & nbr(t(K.ROTARY) & ~crank, d) & (nbr(ax, d, -1) == ax)
    turns = t(K.ROTARY) | (blade & disc)
    slider = slider | (blade & ~disc)
    moves = turns | slider

    # A paddle beside a wheel on the same axis is one of its arms, and carries the next paddle outward.
    C1, C2 = jnp.where(ax == 0, Y, X), jnp.where(ax == 2, Y, Z)
    line = ax * 36 + C1 * 6 + C2
    paddle, wheel = is_("paddle"), is_("wheel")
    hub = jnp.where(wheel, line, -1)
    for _ in range(3):
        new = hub
        for d in range(6):
            cand = nbr(hub, d, -1)
            new = jnp.where(paddle & (new < 0) & ~along(d) & (cand >= 0) & (cand // 36 == ax), cand, new)
        hub = new
    line = jnp.where(hub >= 0, hub, line)
    o1, o2 = C1 - (line % 36) // 6, C2 - line % 6
    rx = jnp.where(ax == 0, 0, o1)
    ry = jnp.where(ax == 0, o1, jnp.where(ax == 2, o2, 0))
    rz = jnp.where(ax == 2, 0, o2)
    off = jnp.sqrt((rx ** 2 + ry ** 2 + rz ** 2).astype(jnp.float32))
    arm = jnp.where(paddle & (off > 0), off * BLOCK, t(K.RAD))

    rad, toothed = t(K.RAD), t(K.TOOTHED)
    rod = lambda d: slider & along(d) & jnp.where(is_("piston") | is_("hammer"), ori == d ^ 1, True)

    def couple(d):
        """Speed of the neighbour in +d as a multiple of mine; 0 = not joined. Second value: only the size is fixed."""
        n = lambda a, f=0: nbr(a, d, f)
        axn, tn = n(ax, -1), n(turns) & ~n(crank)
        t0 = turns & ~crank
        same = ax == axn
        coax = t0 & tn & same & along(d) & (line == n(line, -1))
        arms = t0 & tn & same & ~along(d) & (line == n(line, -1)) & (paddle | n(paddle)) & (paddle | wheel) & (
            n(paddle) | n(wheel))
        c = jnp.where(coax | arms, 1., 0.)
        teeth = toothed & n(toothed)
        ratio = rad / jnp.maximum(n(rad), 1e-3)
        c = jnp.where(teeth & same & ~along(d) & ~(is_("pinion") & n(is_("pinion"))), -ratio, c)
        side_n = n(sgn)
        c = jnp.where(teeth & ~same & along(d), side_n * ratio, c)
        c = jnp.where(teeth & ~same & (axn == d // 2), -sgn * ratio, c)
        loose = (crank & ~along(d) & tn & (axn == d // 2)) | (n(crank) & (axn != d // 2) & t0 & along(d)) | (
            crank & n(crank) & ~along(d) & (axn != d // 2))
        push = (crank & along(d) & nbr(rod(d ^ 1), d)) | (n(crank) & (axn == d // 2) & rod(d)) | (rod(d) & nbr(rod(d ^ 1), d))
        return jnp.where(loose | push, 1., c), loose | push

    # Hands take hold of whatever they point at, or else of the first movable thing within reach.
    rim = t(K.RIM)
    grip = []
    choice = jnp.full_like(ori, -1)
    for d in range(6):
        g_ = nbr(jnp.where(turns & ~crank, jnp.where(along(d), .2, jnp.where(rim, .28, 0.)), jnp.where(slider, SLIDE, 0.)), d, 0.)
        g_ = jnp.where(nbr(crank, d) & (nbr(ax, d, -1) != d // 2), .2, g_)
        grip.append(g_)
        choice = jnp.where((choice < 0) & (g_ > 0), d, choice)
    G_ = jnp.stack(grip)
    at_ori = jnp.take_along_axis(G_, ori[None], 0)[0] > 0
    choice = jnp.where(at_ori, ori, choice)
    hand = is_("handle") & (choice >= 0)
    hand = hand & (jnp.cumsum(hand.ravel()).reshape(hand.shape) <= K.MAX_CREW)
    h_arm = jnp.where(hand, jnp.take_along_axis(G_, jnp.maximum(choice, 0)[None], 0)[0], 0.)
    h_T = h_K = 0.
    for d in range(6):
        a = nbr(jnp.where(choice == d ^ 1, h_arm, 0.), d, 0.)
        h_T, h_K = h_T + HAND_F * a, h_K + HAND_F / HAND_V * a * a

    # Spread each driver's number and the speed ratios through the joints.
    joints = [couple(d) for d in (0, 2, 4)]
    fwd = [c for c, _ in joints]
    into = {0: 0, 2: 1, 4: 2}
    # speed of me per speed of neighbour d
    inv = lambda c: jnp.where(c != 0, 1 / jnp.where(c == 0, 1, c), 0.)
    back = {d: inv(fwd[into[d]]) for d in (0, 2, 4)}
    back.update({d + 1: nbr(fwd[into[d]], d + 1, 0.) for d in (0, 2, 4)})
    seed = moves & (paddle | is_("piston") | is_("screw") | (h_T > 0))
    BIG = 1000.
    wall_ = [jnp.where(back[d] != 0, 0., BIG) for d in range(6)]

    def spread(_, lr):
        lp, rp = lr
        nl, nr = lp[1:-1, 1:-1, 1:-1], rp[1:-1, 1:-1, 1:-1]
        for d in range(6):
            cl = side(lp, d) + wall_[d]
            nr = jnp.where(cl < nl, side(rp, d) * back[d], nr)
            nl = jnp.minimum(cl, nl)
        return inner(lp, nl), inner(rp, jnp.clip(nr, -3e3, 3e3))

    label, ratio = jax.lax.fori_loop(0, SPIN_ITERS, spread, (
        around(jnp.where(seed, IDX * 1., BIG), BIG), around(jnp.where(seed, 1., 0.))))
    label, ratio = label[1:-1, 1:-1, 1:-1].astype(jnp.int32), ratio[1:-1, 1:-1, 1:-1]
    clash = jnp.zeros_like(moves)
    for d, (c, loose) in zip((0, 2, 4), joints):
        want, have = c * ratio, nbr(ratio, d, 0.)
        want, have = jnp.where(loose, jnp.abs(want), want), jnp.where(loose, jnp.abs(have), have)
        clash |= (c != 0) & (label < BIG) & (jnp.abs(want - have) > .01 * (jnp.abs(want) + jnp.abs(have)))

    root = (label == IDX) & seed
    first = jax.lax.top_k(jnp.where(root.ravel(), N - IDX.ravel(), 0), N_MECH)[0]     # index N - value
    first = jnp.where(first > 0, N - first, -1)
    H = (label.ravel()[None] == first[:, None]).astype(jnp.float32)    # [mech, cell]
    r = jnp.abs(ratio)

    # The river runs under y = 0 lanes, the wind above y = 1; whatever stands upstream shelters what is behind it.
    wall = t(K.BLOCKS_FLOW)
    past = jnp.where(paddle, .84, jnp.where(wall, 0., jnp.where(part == 0, 1., .7)))
    past = jnp.concatenate([jnp.ones_like(past[:1]), jnp.cumprod(past, 0)[:-1]], 0)
    lane = past[:, 0]                                             # [x, z] water speed multiplier
    blocked = (lane <= 0).sum(-1, keepdims=True)
    lane = lane * (4. / jnp.maximum(4. - blocked, 1.)) ** (1 / 3)   # a dammed lane sends its water to the open ones
    flow_w = jnp.zeros_like(past).at[:, 0].set(lane)
    flow_a = jnp.where(Y >= 2, past, 0.)

    on_arm = off > 0
    turn = jnp.where(ax == 1, rz, jnp.where(ax == 2, -ry, 0)) / jnp.maximum(off, 1.)
    lift = ax == 0
    sw = jnp.where(lift, sgn, jnp.where(on_arm, turn, jnp.where(ax == 2, 1., sgn)))
    sa = jnp.where(lift, sgn, jnp.where(on_arm, turn, sgn))
    cpw = jnp.where(lift, .35, jnp.where(on_arm, .33, jnp.where(ax == 2, .33, .06)))
    cpa = jnp.where(lift, .38, jnp.where(on_arm, .18, .12))
    lw, la = jnp.where(lift, 2.2, 1.), jnp.where(lift, 3.5, 1.)
    dw = paddle * 2 * cpw * 1000. * AREA / lw * arm * flow_w ** 2
    da = paddle * 2 * cpa * air * AREA / la * arm * flow_a ** 2
    kw = paddle * 2 * cpw * 1000. * AREA / lw ** 2 * arm ** 2 * flow_w
    ka = paddle * 2 * cpa * air * AREA / la ** 2 * arm ** 2 * flow_a

    # What resists. C constant torque, B grows with speed, D with its square (all per block, at its own speed).
    held = jnp.zeros_like(moves)
    for d in range(6):
        held |= nbr(t(K.HOLDS), d)
    hard = pr[..., P["hardness"]]
    below = jnp.take_along_axis(jnp.stack([nbr(part, d, -1) for d in range(6)]), ori[None], 0)[0]
    below_hard = jnp.take_along_axis(jnp.stack([nbr(hard, d, 1.) for d in range(6)]), ori[None], 0)[0]
    on_ground = (Y == 0) & (ori == 3)
    hammer, stone, drum, weight = is_("hammer"), is_("stone"), is_("drum"), is_("weight")
    upright = ax == 1
    is_b = lambda n: below == PART[n]
    crush_at = jnp.where(on_ground, .5, jnp.where(is_b("vessel"), .9, jnp.where(is_b("plate") | is_b("beam") | is_b("stone"), .5, .15)))
    press_at = jnp.where(is_b("plate") | is_b("beam") | is_b("stone"), .8 * sig((below_hard - 2.) / .8), jnp.where(on_ground, .05, 0.))
    aim = jnp.where(upright & (ori == 2), .1, 1.)
    bite = .15 + .85 * sig((hard - 2.6) / .7)
    quern = stone & upright
    whorl = stone & ~upright
    ground_wheel = wheel & (Y == 0) & ~upright
    saw_r, saw_l = blade & turns, blade & slider
    toothmesh = toothed * .02
    C_load = (hammer & upright) * mass * g * SLIDE / 2 + quern * .025 * mass * g + drum * 12. + ground_wheel * 3.
    B_load = whorl * .04 + drum * 15. + ground_wheel * 12. + saw_r * 2.5 + saw_l * 150. * SLIDE ** 2
    D_load = (hammer & ~upright) * mass * (np.pi / 2 * SLIDE) ** 2 / (4 * np.pi)
    C_wt = weight & slider & upright
    slack = jnp.where(slider, .5 * SLIDE, .025) * MU * mass * g * jnp.where(is_("piston"), .2, 1.) + is_("piston") * 1.
    windage = paddle * .25 * air * AREA * arm ** 3 + wheel * .002 * air + saw_r * .002
    # An unheld block has to be steadied by hands and rubs harder.
    slack = slack * jnp.where(held, 1., 1.6)

    m = lambda a: (a * moves).ravel()
    s_ = ratio
    cols = jnp.stack([m(a) for a in (
        r * h_T, r * r * h_K, s_ * sw * dw, r * r * kw, s_ * sa * da, r * r * ka,
        r * (C_load + slack), r * r * (B_load + toothmesh), r ** 3 * (D_load + windage),
        clash * 1., crank * 1., r * r * .5 * mass * arm ** 2 * turns, is_("spring") * 1.,
        C_wt * mass, (hammer & upright) * 1., jnp.ones_like(r) * held)], -1)
    S = H @ cols
    M = dict(zip(("hT", "hK", "wT", "wK", "aT", "aK", "C", "B", "D", "clash", "crank", "I", "spring", "wt", "nh", "held"), S.T))
    # Weights riding with hammers are lifted and dropped with them; with nothing to strike they swing for free.
    M["C"] = M["C"] + jnp.where(M["nh"] > 0, M["wt"] * g * SLIDE / 2, 0.)
    M["free"] = (M["clash"] == 0) * 1.
    # A crank pushed by strokes sticks at the ends of travel unless something heavy carries it over.
    M["carry"] = jnp.where(M["crank"] > 0, .45 + .55 * (M["I"] + M["spring"]) / (M["I"] + M["spring"] + 1.5), 1.)
    grid = dict(mass=mass, ratio=ratio, r=r, arm=arm, H=H, moves=moves, turns=turns, held=held, paddle=paddle, ax=ax, hard=hard,
                bite=bite, hammer=hammer, crush_at=crush_at, press_at=press_at, aim=aim, quern=quern, whorl=whorl, drum=drum,
                ground_wheel=ground_wheel, saw_r=saw_r, saw_l=saw_l, C_load=C_load, B_load=B_load, D_load=D_load,
                hands=hand.sum(), flow_w=flow_w, flow_a=flow_a, upright=upright)
    return M, grid


def _plumbing(ds, pr, gr, g, p0):
    """Pick out pipes, valves, vessels, pistons and screws; work out openings, one-way passages and what flows inside."""
    part, ori = ds.part.ravel(), ds.orient.ravel()
    order = N - jnp.arange(N)
    pd_mask = (part == PART["piston"]) | (part == PART["screw"])
    fl_mask = (part == PART["pipe"]) | (part == PART["valve"]) | (part == PART["vessel"])
    take = lambda mk, k: jax.lax.top_k(jnp.where(mk, order, 0), k)[0]
    val = jnp.concatenate([take(fl_mask, N_FL), take(pd_mask, N_PD)])
    on = val > 0
    cell = jnp.where(on, N - val, 0)
    kind, o = jnp.where(on, part[cell], 0), ori[cell]
    is_ = lambda n: kind == PART[n]
    d6 = jnp.arange(6)
    front, rear = d6 == o[:, None], (d6 ^ 1) == o[:, None]
    pipe, valve, vessel, piston, screw = map(is_, ("pipe", "valve", "vessel", "piston", "screw"))
    aims = (front | rear) & (pipe | valve | screw)[:, None]
    ports = aims | vessel[:, None] | (piston[:, None] & ~rear)
    nb = jnp.asarray(NB)[cell]                                                  # [el, 6]
    el_at = jnp.full(N + 2, -1, jnp.int32).at[jnp.where(on, cell, N + 1)].set(jnp.arange(N_EL), mode="drop").at[N + 1].set(-1)
    ne = el_at[nb]
    far = lambda a: jnp.take_along_axis(a[jnp.maximum(ne, 0)], (d6 ^ 1)[None, :, None], 2)[..., 0]   # their face towards me
    tee_me, tee_nb = pipe[:, None] & ~aims, pipe[jnp.maximum(ne, 0)] & ~far(aims)
    link = on[:, None] & (ne >= 0) & ((ports & far(ports)) | (tee_me & far(aims)) | (aims & tee_nb))
    pair = link[:, None, :] & (ne[:, None, :] == jnp.arange(N_EL)[None, :, None])     # [el, el, dir]

    part_ext = jnp.concatenate([part, jnp.array([0, -2])])
    tgt = part_ext[nb]                                                           # 0 open space, -2 the ground
    y = cell // 4 % 5
    ty = y[:, None] + DY
    openish = aims & (ne < 0) & ((tgt == -2) | jnp.asarray(np.append(K.AIRY, False))[jnp.where(tgt < 0, -1, tgt)]) & on[:, None]
    low = openish & (ty <= 0)
    # What is inside: steam where a plumbed vessel sits by a fire, else water where the river can get in, else air.
    grate = part_ext == PART["grate"]
    hot = vessel & grate[nb].any(1) & link.any(1)
    near = pair.any(-1)

    def soak(_, s):
        return s[0] | (near & s[0][None]).any(1), s[1] | (near & s[1][None]).any(1)
    steam, wet = jax.lax.fori_loop(0, 12, soak, (hot, low.any(1)))
    wet = wet & ~steam & on
    dry = ~steam & ~wet & on
    openish = openish & ((tgt != -2) | wet[:, None])
    med = lambda w, a, s: jnp.where(wet, w, jnp.where(steam, s, a))
    rho_g = jnp.where(wet, g * BLOCK, 0.)                                        # kPa per block of height

    # Nodes: one per fluid element, then the filling side S of every piston/screw, then the emptying side D.
    e = np.concatenate([np.arange(N_FL), N_FL + np.arange(N_PD), N_FL + np.arange(N_PD)])
    S_, D_ = np.zeros(N_NODE, bool), np.zeros(N_NODE, bool)
    S_[N_FL:N_FL + N_PD], D_[N_FL + N_PD:] = True, True
    v_out = front & valve[:, None]           # faces a valve only lets things out of
    v_in = rear & valve[:, None]
    fed_by, fed_to = far(v_out) & link, far(v_in) & link       # neighbour is a valve emptying into / drawing from me
    U = jnp.where(S_[:, None], jnp.where(screw[e][:, None], rear[e], ~fed_to[e]),
                  jnp.where(D_[:, None], jnp.where(screw[e][:, None], front[e], ~fed_by[e]), True))
    out, in_ = ~v_in[e], ~v_out[e]
    pn = pair[e][:, e] & U[:, None] & U[:, d6 ^ 1][None]
    allow = (pn & out[:, None] & in_[:, d6 ^ 1][None]).any(-1)                    # flow row -> column possible
    half = jnp.where(piston[e], .5, 1.)
    gm = med(8., 40., 20.)[e]
    cond = pn.any(-1) * half[:, None] * half[None] * jnp.minimum(gm[:, None], gm[None])

    opn = openish[e] & U
    river = opn & low[e] & wet[e][:, None]
    air_f = opn & dry[e][:, None]
    outlet = opn & ~river & ~air_f
    nozzle = outlet & (tgt[e] == PART["paddle"])
    outlet = outlet & ~nozzle
    tuyere = ports[e] & ~vessel[e][:, None] & grate[nb][e] & jnp.where(piston[e][:, None], jnp.asarray(D_)[:, None], U) & on[e][:, None]
    go = med(8., 40., 20.)[e]
    src = river | air_f
    n_src = src.sum(1)
    face_x = (src & (d6 == 1)).sum(1) / jnp.maximum(n_src, 1)                      # share facing upstream feels the flow
    height = rho_g[e][:, None] * jnp.clip(ty[e], 0, NY)
    wsum = lambda m_, a: (m_ * a).sum(1) / jnp.maximum(m_.sum(1), 1)
    tight = pr[..., P["tight"]].ravel()[cell]
    gap = (1 - tight) ** 2
    leak = (vessel * (.004 + 1.5 * gap) + pipe * (.002 + .3 * gap) + valve * (.002 + .3 * gap) + piston * (.008 + 1.2 * gap)
            + screw * .02) * med(.15, 1., 1.) * on
    limit = pr[..., P["strength"]].ravel()[cell] * 12.                           # kPa a 0.3 m vessel wall can hold
    fw, fa = gr["flow_w"].ravel()[cell], gr["flow_a"].ravel()[cell]
    F = dict(
        cond=cond, allow=allow,
        a_in=(src & in_).sum(1) * go + (piston[e] & dry[e] & S_) * 6.,             # air pistons breathe through a flap
        a_out=(src & out).sum(1) * go * 1.,
        pa_w=wet[e] * face_x * .4 * fw[e] ** 2, pa_a=dry[e] * face_x * .4e-3 * fa[e] ** 2,
        o=(outlet & out).sum(1) * go, po=wsum(outlet, height),
        n=(nozzle & out).sum(1) * med(2., 1., SPOUT)[e], pn=wsum(nozzle, height),
        t=(tuyere & out).sum(1) * dry[e] * G_BED, tface=tuyere & out & dry[e][:, None],
        leak=leak[e] * half, pk=rho_g[e] * y[e], limit=limit[e], wet=wet[e], steam=steam[e],
        boil=hot[e] & ~S_ & ~D_, nozzle=nozzle, height=height, outlet=outlet)
    # Pistons and screws: litres shifted per radian of their own cycle, and which mechanism works them.
    pc = cell[N_FL:]
    own = gr["H"][:, pc] * gr["r"].ravel()[pc][None] * on[N_FL:][None]
    k0 = jnp.where(piston[N_FL:], K_PISTON, jnp.where(screw[N_FL:] & ~dry[N_FL:], K_SCREW, 0.))
    F["k"], F["is_piston"] = own * k0[None], piston[N_FL:]
    # Water slips back between the turns of a screw; steam slips past much more easily unless it fits tightly.
    F["slip"] = jnp.where(screw[N_FL:], jnp.where(steam[N_FL:], .1 + 1.5 * gap[N_FL:], .15), 0.)
    # Jets: lever arm of the paddle in front of each nozzle, per mechanism.
    H_ext = jnp.concatenate([gr["H"] * (gr["r"] * gr["arm"]).ravel()[None], jnp.zeros((N_MECH, 2))], 1)
    F["jet"] = (H_ext[:, nb[e]] * nozzle[None]).sum(-1) / jnp.maximum(nozzle.sum(-1), 1)[None]
    F["e"], F["on_node"], F["facing"] = e, on[e], nb[e]
    # Back to the block grid.
    F["el_at"], F["cell"], F["on"] = el_at, cell, on
    F["kind"] = kind
    back = lambda a, fill=0: jnp.where(el_at[:N] >= 0, a[jnp.maximum(el_at[:N], 0)], fill).reshape(NX, NY, NZ)
    F["plumbed"] = back(link.any(1) | openish.any(1), False)
    F["boiler"] = back(hot, False)
    F["dry_screw"] = back(screw & dry, False)
    F["p_break"] = back(limit, 0.)
    return F


# ---------------------------------------------------------------------------------------------- the coupled solve

def measure(design: Design, mats: Mats, causes: Causes):
    """(Profile, extra) where extra holds the energy accounts and fields used by tests, drawings and `describe`."""
    part = jnp.clip(design.part, 0, K.VOL.shape[0] - 1)
    ds = Design(part, jnp.clip(design.orient, 0, 5), jnp.clip(design.mat, 0, mats.alive.shape[0] - 1))
    pr = mats.props[ds.mat]
    g, air = jnp.clip(causes.gravity, 1., 40.), jnp.clip(causes.air, .05, 10.)
    p0 = 101. * air / 1.2
    solid = part > 0
    is_ = lambda n: part == PART[n]
    M, gr = _mechanics(ds, pr, g, air)
    F = _plumbing(ds, pr, gr, g, p0)
    M["C"] = M["C"] + gr["H"] @ (F["dry_screw"] * gr["r"] * 6.).ravel()
    M["B"] = M["B"] + gr["H"] @ (F["dry_screw"] * gr["r"] ** 2 * 1.).ravel()

    vw, va = jnp.asarray(VW), jnp.asarray(VA)
    c_ = lambda a: a[:, None]
    stream = c_(M["wT"]) * vw ** 2 + c_(M["aT"]) * va ** 2
    way = jnp.where(stream < 0, -1., 1.)                                          # which way each mechanism wants to turn
    A0 = c_(M["hT"]) + jnp.abs(stream)
    Kd = c_(M["hK"]) + c_(M["wK"]) * vw + c_(M["aK"]) * va                         # drivers fade as they are outrun
    B0 = Kd + c_(M["B"]) + 1e-3
    C0, D0, free = c_(M["C"]), c_(M["D"]) + 1e-7, c_(M["free"])
    k = F["k"] * M["carry"][:, None]                                              # [mech, pd]

    # Fire and heat: constants
    grate = is_("grate")
    cond_ = pr[..., P["conduct"]]
    kc = jnp.where(grate, 80., jnp.where(is_("vessel"), 15. + 40. * cond_, .6 + 30. * cond_)) * solid
    gd = []
    faces = jnp.zeros_like(kc)
    for d in range(6):
        kn = nbr(kc, d, 0.)
        if d % 2 == 0:
            gd.append((kc * kn / jnp.maximum(kc + kn, 1e-6))[..., None])
        else:
            gd.append(nbr(gd[d - 1], d, 0.))
        ground = (Y == 0) & (d == 3)
        faces += solid & (nbr(solid, d, False) == 0) & ~ground
    faces = faces[..., None] * 1.
    under = (solid & (Y == 0))[..., None] * .4
    charge = is_("vessel") & ~F["plumbed"]
    own_fuel = pr[..., P["energy"]] > 4.
    fuel_E = jnp.where(own_fuel, pr[..., P["energy"]], jnp.maximum(mats.props[0, P["energy"]], 1.))
    flame = (.75 + .25 * jnp.clip((fuel_E - 10) / 20, 0, 1))[..., None]
    stack = jnp.zeros_like(kc)
    run = jnp.ones_like(solid)
    for h in range(1, NY):                                                        # pipe standing on a fire draws like a chimney
        up = jnp.concatenate([(is_("pipe") & (gr["ax"] == 1))[:, h:], jnp.zeros((NX, h, NZ), bool)], 1)
        run = run & up
        stack += run
    natural = DRAFT * (1 + .6 * stack)[..., None] + G_BED * .5e-3 * air * (gr["flow_a"][..., None] * va) ** 2
    above = nbr(solid, 2, False)[..., None]
    gate = grate[..., None] * 1.
    Ta = jnp.asarray(TA)
    boiler = F["boiler"][..., None]
    el = F["el_at"][:N]
    nodes = lambda a: a[jnp.maximum(el, 0)]                                       # fluid node values back on blocks
    tf = F["tface"]
    t_share = F["t"] / jnp.maximum(tf.sum(1), 1)
    # litres/s per kPa from each node into each cell; a node's six faces are six different cells
    blast = jnp.zeros((N + 2, N_NODE)).at[F["facing"], np.arange(N_NODE)[:, None]].set(tf * t_share[:, None])[:N]
    fan_at = [G_BED * .5e-3 * air * nbr(gr["paddle"] * (gr["ax"] == d // 2) * (gr["r"] * gr["arm"]) ** 2, d, 0.)[..., None]
              for d in range(6)]
    pass_, cond_n = F["allow"][..., None], F["cond"][..., None]
    gf = jnp.where(pass_, cond_n, 1e-5 * cond_n)
    gb = jnp.where(pass_.swapaxes(0, 1), cond_n, 1e-5 * cond_n)
    g_any = jnp.maximum(gf, gb)

    thaw = jnp.where(F["wet"][:, None], jnp.asarray(THAW), 1.)
    pa = c_(F["pa_w"]) * vw ** 2 + c_(F["pa_a"]) * air * va ** 2
    dg = np.arange(N_NODE)
    S_, D_ = N_FL + np.arange(N_PD), N_FL + N_PD + np.arange(N_PD)

    def blown(ph, W):
        """Litres/s of air reaching each fire."""
        air_in = (blast @ jnp.maximum(ph, 0.)).reshape(NX, NY, NZ, NP)
        w2 = around((gr["H"].T @ (W * W)).reshape(NX, NY, NZ, NP))
        fan = 0.
        for d in range(6):
            fan = fan + side(w2, d) * fan_at[d]
        return natural + air_in + fan

    def heat(T, on_boil, Tsat, q_air):
        ma = gate * air * q_air * 1e-3
        Q = ma * AIR_HEAT * flame
        gas = ma * GAS_CP
        up = jnp.where(above, .45, 0.) * gas
        rise = nbr(up, 3, 0.)                                                    # hot smoke washing over the block above a fire
        h = faces * (1.5 + 2.5 * ((T + 273.) / 1000.) ** 3)
        ga = h + under + gas + charge[..., None] * 4.
        gb = jnp.where(on_boil, G_BOIL, 0.)
        diag = gd[0] + gd[1] + gd[2] + gd[3] + rise + gd[4] + gd[5] + ga + gb + 1e-3
        rhs = Q + ga * Ta + gb * Tsat + 1e-3 * Ta
        inv = 1. / diag
        half = [inv * RED, inv * ~RED]
        rest = [~RED * 1., RED * 1.]
        Tp = around(T)
        for s in range(2 * SWEEPS):
            Tp = inner(Tp, (rhs + gd[0] * side(Tp, 0) + gd[1] * side(Tp, 1) + gd[2] * side(Tp, 2) + (gd[3] + rise) * side(Tp, 3)
                            + gd[4] * side(Tp, 4) + gd[5] * side(Tp, 5)) * half[s % 2] + Tp[1:-1, 1:-1, 1:-1] * rest[s % 2])
        T = Tp[1:-1, 1:-1, 1:-1]
        Qb = jnp.where(on_boil, G_BOIL * jnp.maximum(T - Tsat, 0.), 0.)
        return T, Qb, Q, h, ma

    def outer(state, i):
        ph, W, T, on_boil = state
        first = i == 0
        # --- fire
        ps = nodes(ph).reshape(NX, NY, NZ, NP)
        Tsat = 100. + 35. * jnp.log(jnp.maximum(p0 + ps, 5.) / 101.)
        T, Qb, Q, h, ma = heat(T, on_boil, Tsat, blown(ph, W))
        on_boil = boiler & (T >= Tsat)
        steam = Qb / (2.26e6 + 4190. * jnp.maximum(Tsat - Ta, 0.))                # kg/s
        vol = steam * .4615 * (Tsat + 273.) * 1e3                                 # litres/s * kPa, at whatever pressure
        vol = jnp.where(F["boil"][:, None], vol.reshape(N, NP)[F["cell"][F["e"]]], 0.)
        pabs = p0 + jnp.maximum(ph, 0.)
        src, dsrc = vol / pabs, vol / pabs ** 2
        # --- one linear step of pressures and mechanisms together
        L = jnp.where(first, g_any, jnp.where(ph[:, None] > ph[None], gf, gb))
        res = lambda x: jnp.where(x, 1., 1e-5)
        ain, aout = c_(F["a_in"]) * thaw, c_(F["a_out"]) * thaw
        gA = jnp.where((F["a_in"] > 0)[:, None] & (F["a_out"] > 0)[:, None] & (jnp.abs(ain - aout) < 1e-3), ain,
                       jnp.where(first, jnp.maximum(ain, aout), jnp.where(ph < pa, ain, aout) + 1e-5 * jnp.maximum(ain, aout)))
        po, pn_, pk, lim = c_(F["po"]), c_(F["pn"]), c_(F["pk"]), c_(F["limit"])
        gO, gN = c_(F["o"]) * res(first | (ph > po)), c_(F["n"]) * res(first | (ph > pn_))
        gT, gK = c_(F["t"]) * res(first | (ph > 0)), c_(F["leak"]) * res(first | (ph > pk))
        gS = jnp.where(ph > lim, 5., 0.)
        rhs = gA * pa + gO * po + gN * pn_ + gK * pk + gS * lim + src + dsrc * ph
        diag = L.sum(1) + gA + gO + gN + gT + gK + gS + dsrc + 1e-4
        # mechanisms
        dp = ph[S_] - ph[D_]
        drop = jnp.maximum(ph - pn_, 0.)
        dens = jnp.where(F["wet"][:, None], 1000., .6 * (p0 + drop) / 101.)
        jq = gN * drop * 1e-3 * dens                                             # kg/s through each nozzle
        jv = jnp.minimum(jnp.sqrt(2e3 * drop / dens), 500.)
        jT, jK = F["jet"] @ (jq * jv), (F["jet"] ** 2) @ jq
        drive = A0 + jT + k @ dp - C0
        act = jnp.where(first, A0 + (k.sum(1) > 0)[:, None] * 1e6 > C0, drive > 0) * free
        Fm = A0 + jT - C0 + D0 * W * W
        Bm = B0 + jK + 2 * D0 * W
        w_ = act / Bm
        kk = (k[:, :, None] * k[:, None, :])                                     # [mech, pd, pd]
        Mx = jnp.tensordot(kk, w_, ((0,), (0,)))                                  # [pd, pd, probe]
        push = k.T @ (w_ * Fm)
        A = -L
        A = A.at[dg, dg].add(diag)
        A = A.at[S_[:, None], S_[None]].add(Mx).at[D_[:, None], D_[None]].add(Mx)
        A = A.at[S_[:, None], D_[None]].add(-Mx).at[D_[:, None], S_[None]].add(-Mx)
        sl = F["slip"][:, None] * thaw[S_]
        A = A.at[S_, S_].add(sl).at[D_, D_].add(sl).at[S_, D_].add(-sl).at[D_, S_].add(-sl)
        rhs = rhs.at[S_].add(-push).at[D_].add(push)
        ph0 = ph
        ph = _solve(A, rhs)
        dp = ph[S_] - ph[D_]
        W = jnp.maximum(w_ * (Fm + k @ dp), 0.)
        flows = dict(Q=Q, Qb=Qb, h=h, ma=ma, src=src, dsrc=dsrc, ph0=ph0, gO=gO, gN=gN, gA=gA, jT=jT, jK=jK, dp=dp, act=act, L=L)
        return (ph, W, T, on_boil), flows

    T0 = jnp.where(grate[..., None], 700., Ta)
    W0 = free * jnp.maximum(A0 - C0, 0.) / (B0 + jnp.sqrt(D0 * jnp.maximum(A0 - C0, 0.)))
    state = (jnp.zeros((N_NODE, NP)), W0, T0, jnp.broadcast_to(boiler, T0.shape))
    blank = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(outer, state, 0)[1])
    state, fl = jax.lax.fori_loop(0, OUTER, lambda i, c: outer(c[0], i), (state, blank))
    ph, W, T, _ = state
    return _report(ds, mats, pr, g, air, M, gr, F, k, A0, Kd, way, ph, W, T, fl, charge, fuel_E, own_fuel, faces, state)

# ---------------------------------------------------------------------------------------------- what came of it

# MJ of work to do a tonne of each job by hand or machine
PER_TONNE = dict(crush=54., cut=20., press=25., spin=1500.)


def _report(ds, mats, pr, g, air, M, gr, F, k, A0, Kd, way, ph, W, T, fl, charge, fuel_E, own_fuel, faces, state):
    part = ds.part
    c4 = c_ = lambda a: a[..., None]
    solid = part > 0
    H, r = gr["H"], c4(gr["r"])
    to_grid = lambda a: (H.T @ a).reshape(NX, NY, NZ, NP)
    # Speeds are settled to a few percent by now. Where one still runs ahead of what its torque can carry, take the slower.
    B, D = c_(M["B"]) + 1e-3 + Kd + fl["jK"], c_(M["D"]) + 1e-7
    net = jnp.maximum(A0 + fl["jT"] + k @ fl["dp"] - c_(M["C"]), 0.)
    W = jnp.minimum(W, 2 * net / (B + jnp.sqrt(B * B + 4 * D * net)))
    om = to_grid(W) * r
    # --- mechanical power fed in, and the torque it puts on every block
    push = (A0 + fl["jT"] - (Kd + fl["jK"]) * W)
    engine = jnp.einsum("cp,pt->cpt", k, fl["dp"]) * W[:, None]                    # [mech, pd, probe] W, + = fluid drives
    eng_in = jnp.maximum(engine, 0).sum(1)
    # Work brought in by fluid is what boilers and moving streams put into the pipes. A pump driving a water motor only
    # passes on power already counted once.
    vw, va = jnp.asarray(VW), jnp.asarray(VA)
    stream = c4(F["pa_w"]) * vw ** 2 + c4(F["pa_a"]) * air * va ** 2
    head_in = (jnp.maximum(fl["gA"] * (stream - ph), 0.) * stream).sum(0)
    boil_in = (jnp.maximum(fl["src"] + fl["dsrc"] * fl["ph0"], 0.) * jnp.maximum(ph, 0.)).sum(0)
    power = (jnp.maximum(push, 0.) * W).sum(0) + jnp.minimum(eng_in.sum(0), head_in + boil_in)
    torque = jnp.maximum(push, 0.) + eng_in / jnp.maximum(W, 1e-3)
    tough, strength = pr[..., P["toughness"]], pr[..., P["strength"]] * 1e6
    give = jnp.where((part == PART["stone"]) | (part == PART["hammer"]) | (part == PART["weight"]), 1.,
                     .15 + .85 * jnp.minimum(tough / .4, 1.))
    sec = jnp.asarray(K.SEC)[part]
    load = to_grid(torque) / jnp.maximum(r, 1e-3) / c4(jnp.maximum(strength * give * sec, 1e-3))
    whirl = c4(pr[..., P["density"]] * gr["turns"]) * (om * c4(gr["arm"])) ** 2 / c4(strength * give)
    stress = jnp.where(c4(gr["moves"]), load + whirl, 0.).reshape(N, NP)
    snap = sig((1.4 - stress.max(0)) / .08)
    # --- does the fire spare the machine
    lim = jnp.minimum(pr[..., P["melt"]], pr[..., P["ignite"]])
    lim = jnp.where((part == PART["grate"]) & own_fuel, 9999., lim)
    over = jnp.where(c4(solid), jnp.maximum(T - c4(lim), 0.) / 40., 0.).reshape(N, NP)
    sound = jnp.exp(-over.sum(0))
    good = snap * sound

    # --- work done at each tool: power taken from the shaft times how well it is used at that speed
    tot = lambda a: a.reshape(N, NP).sum(0)
    took = (c4(gr["C_load"]) + c4(gr["B_load"]) * om + c4(gr["D_load"]) * om ** 2) * om
    extra = jnp.where(M["nh"] > 0, M["wt"] / jnp.maximum(M["nh"], 1.), 0.)          # weights falling with each hammer
    ride = (H.T @ extra).reshape(NX, NY, NZ) * gr["upright"]
    m_hit = gr["mass"] + ride
    hit = c4(gr["hammer"] * (1. + ride / jnp.maximum(gr["mass"], 1e-3))) * took * c4(gr["aim"])
    blow = m_hit * g * STROKE
    w_max = 2 * np.pi / (2.4 * jnp.sqrt(2 * STROKE / g))
    w_max = c4(w_max * (1 + .6 * jnp.minimum((H.T @ M["spring"]).reshape(NX, NY, NZ), 2.)))
    pace = 1 / (1 + (om / w_max) ** 6)
    bite = c4(gr["bite"])
    tip = om * c4(gr["arm"])
    crush = tot(hit * pace * bite * c4(gr["crush_at"] * blow / (blow + 15.)))
    press = tot(hit * pace * bite * c4(gr["press_at"] * blow / (blow + 80.)))
    grind = c4(gr["quern"]) * took * bite / (1 + (om / 12.) ** 4) * om / (om + .4) * .8
    crush = crush + tot(grind)
    cut = tot(took * bite * (c4(gr["saw_r"]) * bump(tip, 8., .7) + c4(gr["saw_l"]) * bump(om * SLIDE, 1., .7)))
    spin = tot(c4(gr["whorl"]) * took * bump(om, 40., .6)) * .8
    haul = tot(took * (c4(gr["drum"]) * bump(om * .15, .5, .6) + c4(gr["ground_wheel"]) * bump(om * .28, 1., .6)) * .8)
    haul = haul + tot(c4(F["dry_screw"] * jnp.where(gr["upright"], .5, .3)) * (6. * om + om ** 2) * bump(om, 6., 1.))
    po, pn = c4(F["po"]), c4(F["pn"])
    raised = (fl["gO"] * jnp.maximum(ph - po, 0.) * po + fl["gN"] * jnp.maximum(ph - pn, 0.) * pn) * c4(F["wet"]) * jnp.asarray(THAW)
    lift = raised.sum(0)
    # --- heat put to use
    Ta = jnp.asarray(TA)
    grate = c4(part == PART["grate"])
    lost = fl["h"] * jnp.maximum(T - Ta, 0.)
    fire_in = tot(fl["Q"])
    # The temperature field is nearly but not quite settled; never credit more warmth than the fire gave.
    # Steam gives its heat to the room when it condenses there, whether or not it did some work on the way.
    steam_heat = tot(fl["Qb"])
    spare = jnp.maximum(fire_in - steam_heat, 0.)
    warm = tot(jnp.where(grate, .25, 1.) * lost) * jnp.minimum(1., spare / jnp.maximum(tot(lost), 1.))
    warm = warm + .8 * jnp.minimum(steam_heat, fire_in)
    # Ore can be laid in the open fire, or kept clean in a dry vessel beside it.
    spot = jnp.where(grate, .9 * T, jnp.where(c4(charge), T, -273.)).reshape(N, NP)
    amount = jnp.where(grate, .25, c4(charge * 1.) * 2.4).reshape(N, 1) * sig((spot - 350.) / 50.)
    top = spot.max(0)
    smelt = (amount * sig((spot - (top - 90.)) / 25.)).sum(0)
    temp = jnp.where(top > Ta, top * jnp.minimum(sound * 5., 1.), Ta)
    temp = jnp.maximum(temp, Ta)

    alive_ok = jnp.all(jnp.where(solid, mats.alive[ds.mat], True))
    # Everything has to hang together and stand on the ground.
    built = alive_ok & jnp.all(reach(solid, jnp.asarray(Y == 0)) == solid) & solid.any()

    use = jnp.stack([crush, cut, lift, warm, jnp.zeros(NP), haul, press, spin], -1) * good[:, None] * built   # W
    wk = WEEK / 1e6
    eff = jnp.stack([use[:, 0] * wk / PER_TONNE["crush"], use[:, 1] * wk / PER_TONNE["cut"],
                     use[:, 2] / g * WEEK * 1e-6, use[:, 3] / 1e3, smelt * good * built, use[:, 5] / 1e3,
                     use[:, 6] * wk / PER_TONNE["press"], use[:, 7] * wk / PER_TONNE["spin"]], -1)
    eff = jnp.where(eff > 1e-5, jnp.minimum(eff, 1e5), 0.)
    fuel = tot(fl["ma"] / c4(fuel_E * 1e6)) * AIR_HEAT / .85 * WEEK * built

    # --- how long and how safely
    ratio = jnp.where(c4(F["on_node"]), jnp.maximum(ph, 0.) / jnp.maximum(c4(F["limit"]), 1e-3), 0.)
    el_t = tough.ravel()[F["cell"][F["e"]]]
    hot = F["steam"]
    risk = sig((ratio - .85) / .05) * (1.15 - .5 * c4(el_t)) + c4(hot * (1 - el_t) ** 2) * jnp.minimum(ratio, 1.) * .15
    risk = jnp.clip(risk, 0, 1)
    burst = jnp.clip(jnp.where(c4(F["on_node"]), risk, 0.).max((0, 1)), 0., 1.)
    burst = jnp.where(burst < 1e-6, 0., burst)
    st = jnp.minimum(stress.max(1), 1.5)
    moving = om.reshape(N, NP).max(1) > .01
    rub = jnp.where(((took > 1.) & c4(gr["hammer"] | gr["quern"] | gr["saw_r"] | gr["saw_l"])).any(-1), .03 / (1 + gr["hard"] ** 1.5), 0.).ravel()
    scorch = .2 * (1 - jnp.exp(-over.max(1)))
    rate = jnp.where(solid.ravel(), 1 / 2500., 0.) + moving * (1 / 1200. + .03 * st ** 4) + rub + scorch
    rate = rate * jnp.where((gr["moves"] & ~gr["held"]).ravel(), 1.5, 1.)
    life = jnp.clip(1. / jnp.maximum(rate.max() + .1 * rate.sum() + burst, 1e-6), 1., 5000.) * solid.any()
    mass = segsum(gr["mass"].ravel(), jnp.where(solid, ds.mat, -1).ravel(), mats.alive.shape[0], q=1e-3)

    best = jnp.argmax(power)
    spin_ = (H.T @ (W * way)[:, best]).reshape(NX, NY, NZ) * gr["ratio"]
    fin = lambda a: jnp.nan_to_num(a, nan=0., posinf=0., neginf=0.)
    finite = jnp.isfinite(ph).all() & jnp.isfinite(W).all() & jnp.isfinite(T).all()
    prof = Profile(effect=fin(eff), temp=fin(temp), fuel=fin(fuel), crew=gr["hands"].astype(jnp.float32), mass=mass, life=fin(life),
                   burst=fin(burst), power=fin(power) * built, omega=fin(spin_) * built,
                   ok=built & finite & ((eff > 1e-3).any() | ((power * good) > .5).any()))
    extra_ = dict(use=use, power=power, good=good, W=W, om=om, T=T, ph=ph, fire_in=fire_in, engine=engine.sum(1), eng_in=eng_in, fl=fl,
                  driver=(push * W), head_in=head_in, boil_in=boil_in, stress=stress.reshape(NX, NY, NZ, NP), steam_heat=steam_heat,
                  air_kg=tot(fl["ma"]), built=built, H=H, ratio=gr["ratio"], F=F, state=state, sound=sound, snap=snap, raised=raised,
                  clash=M["clash"], dp=fl["dp"], M=M)
    return prof, extra_


def evaluate(design: Design, mats: Mats, causes: Causes) -> Profile:
    return measure(design, mats, causes)[0]
