"""What does a pile of parts do? Solved from the parts and their neighbours alone.

Every block has its own law: how much torque it gives or takes at its speed, how much fluid it passes at its
pressure, how much heat it makes, takes and leaks at its temperature. Neighbours exchange these through ports.

Three kinds of link are far stiffer than the rest: metal-to-metal drive, open pipe-to-pipe passages, and one-way
valves. Stepping those explicitly would need thousands of tiny steps, so they are taken at their implicit limit:
blocks joined by stiff drive share one speed (each with its own ratio to it), blocks joined by open passages share
one pressure. Which blocks those are is found by neighbours passing labels to each other, never by looking for a
known arrangement. What is left (drive speeds, pressures, temperatures) is then relaxed together to a steady state.

Everything is an average over the working cycle. Units are SI inside.
"""
import jax
import jax.numpy as jnp
import numpy as np
from kindling.core import config as K
from kindling.core.names import E as FX, N_PARTS, P as PR, PART as P, PROBES
from kindling.core.state import Profile
from kindling.core.struct import struct
from . import parts as Q

SHAPE = K.DESIGN_SHAPE
N = K.N_BLOCKS
NP = K.N_PROBES
KM = 8            # separately turning groups followed (the rest stand still)
KF = 8            # separate fluid spaces followed
CYL = 12          # cylinders followed
FLAME_U = 1.2     # m/s: a flame-filled cylinder moving this fast has no time to cool
FLAME_WORK = .04  # most of a fire's heat that flame-filled cylinders can turn into work
SPREAD = 7        # rounds of label passing; each round sweeps all six directions in turn
OUTER = 9         # rounds of joint relaxation
BISECT = 14
HEAT_SWEEPS = 2   # per outer round
CREW_MAX = 8.0
_XYZ = np.stack(np.meshgrid(*[np.arange(s) for s in SHAPE], indexing="ij"), 0)
Y = _XYZ[1]


def nb(a, d, fill=0):
    """Value held by the neighbour of every block in direction d (ORIENTS order)."""
    ax, back = d // 2, d % 2
    lo = [(0, 0, 0)] * a.ndim
    lo[ax] = (1, -1, 0) if back else (-1, 1, 0)
    return jax.lax.pad(a, jnp.asarray(fill, a.dtype), lo)


keep_apart = jax.lax.optimization_barrier      # stops the compiler from redoing shared work inside every user of it


def groups(link, ratio):
    """Neighbours pass on the lowest block number they have heard of, with their speed ratio to it.
    -> label, ratio to the root block, direction of the block it was heard from (-1 at roots)."""
    label = jnp.arange(N, dtype=jnp.int32).reshape(SHAPE)
    a = jnp.ones(SHAPE, jnp.float32)
    via = jnp.full(SHAPE, -1, jnp.int32)

    def sweep(s, _):
        label, a, via = s
        for d in (1, 3, 5, 0, 2, 4):
            nl = nb(label, d, N)
            take = link[d] & (nl < label)
            a = jnp.where(take, nb(a, d) * ratio[d], a)
            label = jnp.where(take, nl, label)
            via = jnp.where(take, d, via)
        return (label, a, via), None
    (label, a, via), _ = jax.lax.scan(sweep, (label, a, via), None, length=SPREAD)
    return label, a, via


def number(label, seed, k):
    """Compact numbers 0..k-1 for groups whose root block is marked in `seed`; k means not followed."""
    root = seed.reshape(-1) & (label.reshape(-1) == jnp.arange(N))
    order = jnp.where(root, jnp.cumsum(root) - 1, k)
    return jnp.minimum(order[label.reshape(-1)], k)


def solve_up(f, lo, hi, n):
    """Root of a decreasing function by halving."""
    def half(s, _):
        lo, hi = s
        m = .5 * (lo + hi)
        up = f(m) > 0
        return (jnp.where(up, m, lo), jnp.where(up, hi, m)), None
    (lo, hi), _ = jax.lax.scan(half, (lo, hi), None, length=n)
    return .5 * (lo + hi)


@struct
class Ledger:
    """Where the energy went, W, per probe. For tests, the drawings and `explain`; all measured, nothing inferred."""
    water_wind: jnp.ndarray    # [NP] taken from moving water and air
    crew: jnp.ndarray          # [NP] taken from people
    steam: jnp.ndarray         # [NP] shaft work given by hot fluid to pistons
    pumped: jnp.ndarray        # [NP] work pistons do on fluid
    useful: jnp.ndarray        # [NP, 8] W of useful work or heat, by effect
    lost: jnp.ndarray          # [NP] W of rubbing, slapping and wasted tool power
    fire: jnp.ndarray          # [NP] W released by burning
    flue: jnp.ndarray          # [NP] W carried off by smoke
    to_steam: jnp.ndarray      # [NP] W that boiled water
    speed: jnp.ndarray         # [6,5,4,NP] own speed of each block (rad/s, or m/s for pushing parts)
    heat: jnp.ndarray          # [6,5,4,NP] C
    pressure: jnp.ndarray      # [6,5,4,NP] Pa above air, fluid parts and pistons
    strain: jnp.ndarray        # [6,5,4] worst load / what the part can carry
    group: jnp.ndarray         # [6,5,4] int32 turning group, KM = none
    space: jnp.ndarray         # [6,5,4] int32 fluid space, KF = none
    unsettled: jnp.ndarray     # [NP] relative change of speeds in the last round (0 = steady)
    trimmed: jnp.ndarray       # [NP] W of tool work cut off at the meter because the solution had not quite settled
    trimmed_heat: jnp.ndarray  # [NP] the same for heat, W


def _measure(part, orient, mat, props, causes, probes):
    f32 = jnp.float32
    is_ = lambda n: part == P[n]
    tab = lambda t: jnp.asarray(t)[part]
    g, rho = causes.gravity, causes.air
    v_w, v_a, t_air = probes[:, 0], probes[:, 1], probes[:, 2]
    liquid = (t_air > 0).astype(f32)                                       # rivers and wells are open
    prop = props[mat]                                                      # [6,5,4,12]
    pr = lambda n: prop[..., PR[n]]

    # --- things that are not joined to the ground fall away and take no part ---
    solid = part > 0
    touch = [solid & nb(solid, d, False) for d in range(6)]
    grounded = solid & (Y == 0)
    def reach(s, _):
        for d in (3, 2, 1, 0, 5, 4):
            s = s | (touch[d] & nb(s, d, False))
        return s, None
    grounded, _ = jax.lax.scan(reach, grounded, None, length=6)
    all_up = jnp.all(grounded == solid)
    part = jnp.where(grounded, part, 0)
    solid = part > 0
    mass = tab(Q.FILL) * pr("density")

    ax = orient // 2
    along = [ax == d // 2 for d in range(6)]
    n_part = [nb(part, d) for d in range(6)]
    n_or = [nb(orient, d) for d in range(6)]
    T_ = lambda t: [jnp.asarray(t)[p] for p in n_part]
    n_is = lambda n: [p == P[n] for p in n_part]
    n_along = [o // 2 == d // 2 for d, o in enumerate(n_or)]
    n_empty = [p == 0 for p in n_part]

    # ================= who drives whom =================
    rot, n_rot = tab(Q.ROT), T_(Q.ROT)
    tooth, n_tooth = tab(Q.TOOTHED), T_(Q.TOOTHED)
    crank, n_crank = is_("crank"), n_is("crank")
    blade, paddle = is_("blade"), is_("paddle")
    rad, n_rad = tab(Q.RADIUS), T_(Q.RADIUS)
    crank_end = [crank & ~along[d] for d in range(6)]                      # turning side of a crank
    n_crank_end = [n_crank[d] & ~n_along[d] for d in range(6)]
    blade_spun = blade & jnp.any(jnp.stack([(n_rot[d] & n_along[d]) for d in range(6)]), 0)
    n_blade_spun = [nb(blade_spun, d, False) for d in range(6)]
    free_beam = is_("beam") & ~((ax == 1) & (Y == 0))                      # a post standing on the ground cannot slide
    rec = tab(Q.ANY_REC) & ~blade_spun
    rod = [(rec & ~(is_("hammer") & (d == 3))) | ((crank | free_beam) & along[d]) | (is_("piston") & (orient == d))
           for d in range(6)]
    piston = is_("piston")
    n_wheel = n_is("wheel")
    on_rim = [paddle & n_wheel[d] & (n_or[d] // 2 == ax) & ~along[d] for d in range(6)]
    rimmed = jnp.any(jnp.stack(on_rim), 0)                                  # swings round its wheel, so touches nothing else
    link, ratio = [], []
    for d in range(6):
        o = d ^ 1
        n_rimmed = nb(rimmed, d, False)
        same_axis = rot & n_rot[d] & along[d] & n_along[d] & ~rimmed & ~n_rimmed
        mesh = tooth & n_tooth[d] & ~along[d] & ~n_along[d]
        rim = on_rim[d] | nb(on_rim[o], d, False)
        throw = (crank_end[d] & n_rot[d] & n_along[d]) | (rot & along[d] & n_crank_end[d]) | (crank_end[d] & n_crank_end[d])
        spun = (blade_spun & n_rot[d] & n_along[d]) | (n_blade_spun[d] & rot & along[d])
        push = rod[d] & nb(rod[o], d, False) & ~(crank & n_crank[d])
        r = jnp.ones(SHAPE, f32)
        r = jnp.where(mesh, jnp.where(ax == n_or[d] // 2, -1., 1.) * n_rad[d] / jnp.maximum(rad, .05), r)
        r = jnp.where(spun, jnp.where(blade, Q.BLADE_R, 1 / Q.BLADE_R), r)
        r = jnp.where(push & n_crank[d], Q.THROW, r)
        r = jnp.where(push & crank, 1 / Q.THROW, r)
        link.append(same_axis | mesh | rim | throw | spun | push)
        ratio.append(r)
    # A handle hangs on one moving neighbour and passes nothing on.
    moving = rot | crank | blade | is_("hammer") | is_("weight") | is_("spring") | is_("piston") | free_beam
    n_moving = [nb(moving, d, False) for d in range(6)]
    n_beam = n_is("beam")
    score = jnp.stack([jnp.where(n_moving[d], 2. - 1.5 * n_beam[d] + .5 * (orient == d), 0.) for d in range(6)])
    grip = jnp.argmax(score, 0)
    gripped = is_("handle") & (score.max(0) > 0)
    n_grip = tab(Q.RIM_GRIP)
    arm_d = []
    for d in range(6):
        turning = n_rot[d] | n_crank[d] | n_blade_spun[d]
        arm = jnp.where(nb(n_grip, d, False) & ~n_along[d], Q.RIM_ARM, Q.CRANK_ARM)
        arm_d.append(jnp.where(turning, jnp.where(n_blade_spun[d], 1., arm), Q.LEVER))
    label, a, via = groups(link, ratio)
    clash = jnp.zeros(SHAPE, f32)
    for d in range(6):
        off = jnp.abs(nb(a, d) * ratio[d] - a) > .02 * jnp.abs(a)
        clash = clash + (link[d] & (nb(label, d, N) == label) & off)
    pick = lambda per_d: jnp.select([grip == d for d in range(6)], per_d)
    label = jnp.where(gripped, pick([nb(label, d, N) for d in range(6)]), label)
    a = jnp.where(gripped, pick([nb(a, d) * arm_d[d] for d in range(6)]), a)
    via = jnp.where(gripped, grip, via)
    held = [gripped & (grip == d) for d in range(6)]
    has_mate = jnp.any(jnp.stack(link), 0) | jnp.any(jnp.stack([nb(held[d ^ 1], d, False) for d in range(6)]), 0)
    gid = number(label, has_mate & moving, KM)
    gid = jnp.where((moving | gripped).reshape(-1), gid, KM)
    M = (gid[:, None] == jnp.arange(KM)).astype(f32)                       # [N, KM] membership
    runs = (gid < KM).reshape(SHAPE)
    af = jnp.where(runs, jnp.clip(a, -1e4, 1e4), 0.)
    aa = jnp.abs(af)
    M, runs, af, aa = keep_apart((M, runs, af, aa))
    gsum = lambda x: x.reshape(N, -1).T @ M                                 # [..., KM] sums over each group

    # ================= speeds and forces that depend on where a block stands =================
    # water at y=0 and wind at y>=2 come along +x; blocks upstream take their share or block it
    plate = is_("plate")
    before = lambda m: jnp.cumsum(m.astype(f32), 0) - m
    let_by = .8 ** before(paddle & (runs)) * jnp.where(before(plate) > 0, .1, 1.)
    race = 1 + .07 * ((n_part[4] == P["plate"]) + (n_part[5] == P["plate"]))   # side walls crowd the flow through the wheel
    in_water, in_wind = Y == 0, Y >= 2
    v = jnp.where(in_water[..., None], v_w * race[..., None], 0.) + jnp.where(in_wind[..., None], v_a, 0.)
    v = v * let_by[..., None]
    dens = jnp.where(in_water, 1000., rho)
    # which way does the stream turn it?
    arm = jnp.where(rimmed, 1., .5)
    # axis x: vanes set at a slant, like a sail wheel. axis y or z: the stream pushes flat boards.
    hub_up = on_rim[2].astype(f32) - on_rim[3]                              # hub above: stream pushes the bottom of the wheel
    hub_side = on_rim[5].astype(f32) - on_rim[4]
    side = jnp.where(rimmed, jnp.where(ax == 2, hub_up, hub_side), jnp.where(in_water, .55, .3))
    big = rimmed & ~in_water
    kick = jnp.where(ax == 0, jnp.where(big, .6, .4), 1.2 * side)           # torque at rest / (q A r)
    tip = jnp.where(ax == 0, jnp.where(in_water, 1.1, jnp.where(big, 2.4, 1.8)), 1.)     # runaway tip speed / stream speed
    v, kick, arm, tip, dens = keep_apart((v, kick, arm, tip, dens))
    q = .5 * dens[..., None] * v * v
    t0 = jnp.where(paddle & runs, kick * arm, 0.)[..., None] * q             # Nm at rest
    slope = jnp.abs(t0) * (arm / tip)[..., None] / jnp.maximum(v, .1)
    churn = jnp.where(paddle & runs, .03 * arm ** 3, 0.)[..., None] * jnp.where(in_water[..., None], 1000. * liquid, rho)
    stuck = jnp.where(paddle & runs & in_water, 800., 0.)[..., None] * (1 - liquid)      # frozen in

    # ================= what each tool and bearing takes =================
    hammer, stone, drum, screw = is_("hammer"), is_("stone"), is_("drum"), is_("screw")
    near = lambda n: sum(x.astype(f32) for x in n_is(n))
    hang = hammer * sum(nb(jnp.where(is_("weight"), mass, 0.), d) for d in range(6))
    m_head = mass + jnp.minimum(hang, 300.)
    # screws standing in the water hand it up to each other
    wet_screw = screw & (ax == 1) & (Y == 0)
    for _ in range(4):
        wet_screw = wet_screw | (screw & (ax == 1) & nb(wet_screw, 3, False))
    screw_t = 1000. * g * .004 * Q.EDGE
    tool = (jnp.where(hammer, .5 * m_head * g, 0.) + jnp.where(blade, 100., 0.)
            + jnp.where(stone, .06 * mass * g, 0.) + jnp.where(drum, 60., 0.)
            + jnp.where(screw & ~wet_screw, 5., 0.))
    screwed = keep_apart(jnp.where(wet_screw, screw_t, 0.))
    tool_p = tool[..., None] + screwed[..., None] * liquid
    firm = jnp.clip((pr("hardness") - .6) / 1.2, 0., 1.)                    # grass, meat and mud bend and drag
    propped = near("beam") + near("plate") > 0
    mu = jnp.where(propped, .06, .15)
    slides = runs & (tab(Q.CARRY) > 0) & ~rot & ~crank & ~is_("handle") & ~blade_spun
    # weight on bearings and slides, teeth and pins, gears that fight each other, and floppy stuff
    rub = (mu * mass * g * tab(Q.BEARING) * jnp.where(blade_spun, .1, 1.) + jnp.where(tooth | crank, .6, .1)
           + 400. * clash + 8. * (1 - firm) * ~is_("spring"))
    visc = jnp.where(runs, .12, 0.) + jnp.where(hammer | is_("piston"), 6., 0.)
    rub_on = rub * runs
    tool, visc, rub_on = keep_apart((tool, visc, rub_on))
    take = (tool_p + rub_on[..., None] + stuck)
    t0, slope, churn, take, tool_p = keep_apart((t0, slope, churn, take, tool_p))

    # group totals, referred to the group's own speed w (rad/s of its root block)
    push0 = gsum(af[..., None] * t0)                                       # [NP, KM] signed torque of streams
    drag1 = gsum(aa[..., None] ** 2 * (slope + visc[..., None]))
    drag2 = gsum(aa[..., None] ** 3 * churn)
    load = gsum(aa[..., None] * take)
    load2 = gsum(aa[..., None] ** 2 * take)
    creep = .04 * load / jnp.maximum(load2, 1e-6)                           # speed below which rubbing parts only creep
    # nobody stands at a handle that turns nothing worth turning
    purpose = gsum(((tool + screwed > 0) | piston | (paddle & (Y == 1) & (near("grate") > 0))).astype(f32))[0] > 0
    hands = jnp.where(gripped & runs & (M @ purpose.astype(f32) > 0).reshape(SHAPE), 1., 0.)
    share = jnp.minimum(1., CREW_MAX / jnp.maximum(hands.sum(), 1.))
    hand0 = gsum((aa * hands) * Q.PUSH_N * share)[0]                        # [KM]
    hand1 = gsum(aa ** 2 * hands * Q.PUSH_N * share / Q.WALK)[0]
    inertia = gsum(aa ** 2 * jnp.where(rot, .5 * mass * rad ** 2, jnp.where(slides, mass, 0.)))[0]
    # work that weights and springs hold between strokes, J
    spare = gsum(jnp.where(is_("weight"), mass * g * .3, 0.) + jnp.where(is_("spring"), pr("strength") * pr("toughness") * 3., 0.))[0]

    # ================= fluid spaces =================
    valve, pipe, vessel = is_("valve"), is_("pipe"), is_("vessel")
    n_piston, n_valve, n_pipe, n_vessel, n_grate = map(n_is, ("piston", "valve", "pipe", "vessel", "grate"))
    bore_d = [piston & (orient != d) for d in range(6)]                     # sides of a cylinder that can have a port
    n_bore = [n_piston[d] & (n_or[d] != (d ^ 1)) for d in range(6)]
    back_on_piston = valve & jnp.any(jnp.stack([n_bore[d] & (orient == (d ^ 1)) for d in range(6)]), 0)
    port = [vessel | ((pipe | valve) & along[d]) for d in range(6)]
    n_port = [nb(port[d ^ 1], d, False) for d in range(6)]
    gate_out = [valve & (orient == d) & ~back_on_piston for d in range(6)]
    open_pass = [port[d] & n_port[d] & ~gate_out[d] & ~nb(gate_out[d ^ 1], d, False) for d in range(6)]
    fluid = vessel | pipe | valve
    flabel, _, _ = groups(open_pass, [jnp.ones(SHAPE, f32)] * 6)
    pinned = jnp.any(jnp.stack([port[d] & (n_bore[d] | n_port[d] | (n_grate[d] & ~vessel)) for d in range(6)]), 0)
    # a lone pot with nothing leading out of it is a crucible, not a boiler
    kin = jnp.zeros(N + 1, bool).at[flabel.reshape(-1)].max(((pinned | pipe | valve) & fluid).reshape(-1))[:N]
    fid = jnp.where(fluid.reshape(-1), number(flabel, kin.reshape(SHAPE), KF), KF)
    Z = (fid[:, None] == jnp.arange(KF)).astype(f32)
    followed = (fid < KF).reshape(SHAPE)
    fsum = lambda x: x.reshape(N, -1).T @ Z
    fid3 = fid.reshape(SHAPE)

    leak_wall = Q.WALL_LEAK * (1.02 - jnp.clip(pr("tight"), 0, 1))
    z0 = jnp.zeros(SHAPE, f32)
    river_in = river_out = air_in = air_out = blast = z0
    for d in range(6):
        end = pipe & along[d]
        lets_out = end | (valve & (orient == d))
        lets_in = end | (valve & (orient == (d ^ 1)))
        out_there = n_empty[d]
        if d == 3:
            under = Y == 0
            river_in = river_in + (lets_in & under)
            river_out = river_out + (lets_out & under)
            out_there = out_there & ~under
        air_in = air_in + (lets_in & (out_there | n_grate[d]))                # air, or flame from a fire
        air_out = air_out + (lets_out & out_there)
        blast = blast + (lets_out & n_grate[d])
    head_m = Y + .5
    Gri, Gro, Gai, Gao, Gbl = [Q.PORT * fsum(x)[0] for x in (river_in, river_out, air_in, air_out, blast)]
    Hout = fsum(air_out * head_m)[0] * Q.PORT / jnp.maximum(Gao, 1e-12)
    Gleak = fsum(leak_wall)[0] + 1e-11
    # valves standing between two spaces
    gate = jnp.zeros((KF, KF), f32)
    for d in range(6):
        ok = (gate_out[d] & n_port[d] & ~nb(gate_out[d ^ 1], d, False)).astype(f32).reshape(N)
        gate = gate + (Z * ok[:, None]).T @ (nb(fid3, d, KF).reshape(N)[:, None] == jnp.arange(KF)).astype(f32)
    gate = gate * Q.PORT * (1 - jnp.eye(KF))

    # cylinder ports: what it draws in through, and what it pushes out through
    own_leak = .03 * (1.02 - pr("tight"))
    s_in, s_out = piston * (.002 + own_leak), piston * (.02 + own_leak)     # near the end of its stroke it uncovers a gap
    Ain, Aout = jnp.zeros((N, KF), f32), jnp.zeros((N, KF), f32)
    fire_in, fire_out, tot_in, tot_out = [], [], s_in, s_out
    tripped = z0
    turner = jnp.where(rot | crank, gid.reshape(SHAPE), KM)
    near_turner = [nb(turner, d, KM) for d in range(6)]
    for d in range(6):
        both = bore_d[d] & ((n_pipe[d] & n_along[d]) | n_vessel[d])
        inn = (bore_d[d] & n_valve[d] & (n_or[d] == (d ^ 1))) | both
        out = (bore_d[d] & n_valve[d] & (n_or[d] == d)) | both
        tot_in, tot_out = tot_in + inn, tot_out + out
        hot = (bore_d[d] & n_grate[d]).astype(f32)
        tot_in, tot_out = tot_in + hot, tot_out + hot
        fire_in.append(hot)
        fire_out.append(hot)
        Zn = (nb(fid3, d, KF).reshape(N)[:, None] == jnp.arange(KF)).astype(f32)
        Ain = Ain + Zn * inn.reshape(N)[:, None]
        Aout = Aout + Zn * out.reshape(N)[:, None]
        # A valve beside a cylinder is knocked open and shut in step if something turning in the same group also
        # touches the valve; touched by the piston alone it is only nudged at the end of the stroke.
        geared = jnp.any(jnp.stack([(near_turner[e] < KM) for e in range(6)]), 0)
        tripped = tripped + (bore_d[d] & n_valve[d] & n_along[d]) * (.28 + .22 * nb(geared, d, False))
    Ain, Aout = Ain / tot_in.reshape(N)[:, None].clip(1e-9), Aout / tot_out.reshape(N)[:, None].clip(1e-9)
    Ain, Aout, tripped, tot_in, tot_out, Z, fire_in, fire_out = keep_apart((Ain, Aout, tripped, tot_in, tot_out, Z, fire_in, fire_out))
    beta = Aout - Ain                                                       # net share moved into each space
    timing = jnp.clip(.3 + tripped, 0., .95)[..., None]
    straight = piston * (1 - timing[..., 0])                                # steam that slips straight through
    slip_k = (Ain * straight.reshape(N)[:, None]).sum(0) * 2e-8
    puff = (.5 * Q.BORE) ** 2 / Q.PORT * piston * (1 / jnp.maximum(tot_in, 1e-3) + 1 / jnp.maximum(tot_out, 1e-3))
    halfbore = jnp.where(piston & runs, .5 * Q.BORE, 0.)
    # is it water or air that moves? set by what the drawing ports lie in
    river = Gri / jnp.maximum(Gri + Gai, 1e-12)
    wet_k = river
    has_river = Gri > 0
    for _ in range(3):
        w_i = Ain @ wet_k
        w_new = (Aout * w_i[:, None] * halfbore.reshape(N)[:, None]).sum(0) / jnp.maximum(
            (Aout * halfbore.reshape(N)[:, None]).sum(0), 1e-9)
        w_gate = (gate * wet_k[:, None]).sum(0) / jnp.maximum(gate.sum(0), 1e-12)
        wet_k = jnp.where(has_river, river, jnp.maximum(w_new, w_gate))
    wet = wet_k * liquid[:, None]                                           # [NP, KF]
    Gri_p = Gri * liquid[:, None]
    lift_pa = 1000. * g * Hout * wet

    # A cylinder that breathes straight from a fire fills with flame, which shrinks as it cools and lets the air push
    # the piston home. Weak unless a valve shuts the flame off in time.
    lick, lick_at = z0, jnp.zeros(SHAPE, jnp.int32)
    here = jnp.arange(N, dtype=jnp.int32).reshape(SHAPE)
    grate_id = jnp.where(is_("grate"), here, -1)
    for d in range(6):
        through = nb(jnp.where(valve & (orient == (d ^ 1)), nb(grate_id, d, -1), -1), d, -1)     # fire behind an inlet valve
        flame = jnp.where(bore_d[d], jnp.maximum(nb(grate_id, d, -1), through), -1)
        better = (flame >= 0) & (lick == 0)
        lick = jnp.where(better, timing[..., 0] - jnp.where(through >= 0, 0., .15), lick)
        lick_at = jnp.where(better, flame, lick_at)

    # ================= fire and heat =================
    grate = is_("grate")
    wood = props[K.WOOD]
    bin_e, bin_ok = z0, jnp.zeros(SHAPE, bool)
    for d in range(6):
        e = nb(pr("energy") * (pr("ignite") < 2000), d)
        good = (orient == d) & (e > 3) & (n_part[d] > 0)
        bin_e = jnp.where(good, e, bin_e)
        bin_ok = bin_ok | good
    fuel_e = jnp.where(bin_ok, bin_e, wood[PR["energy"]] * (wood[PR["ignite"]] < 2000))     # MJ/kg
    burns = grate & (fuel_e > 1)
    heat_kg = Q.AIR_HEAT * fuel_e / (fuel_e + 4.)                           # J per kg of air
    fuel_kg = 3. / jnp.maximum(fuel_e, 1.)                                  # kg fuel per kg air
    open_side = [n_empty[d] & ((Y > 0) if d == 3 else True) for d in range(6)]
    n_open = sum(x.astype(f32) for x in open_side)
    above = nb((pipe & (ax == 1)).astype(f32), 2)
    stack = above
    for _ in range(3):
        stack = above * (1 + nb(stack, 2))
    breeze = 1 + .06 * v_a * jnp.where(before(plate) > 0, 0., 1.)[..., None]
    own_draft = (Q.DRAFT * rho / 1.2 * jnp.sqrt(g / 9.8) * (.15 + .85 * jnp.minimum(n_open, 2) / 2)
                 * jnp.sqrt(1 + 1.5 * stack))[..., None] * jnp.where(n_open[..., None] > 0, breeze, 1.)
    kb = jnp.where(is_("vessel"), 4., .15) + 9.0 * jnp.clip(pr("conduct"), 0, 1)
    kb = jnp.where(grate, 12., kb)                                          # flames lick whatever stands beside them
    kc = [jnp.where(touch[d] & solid & nb(solid, d, False), kb * nb(kb, d) / jnp.maximum(kb + nb(kb, d), 1e-3) * 2, 0.)
          for d in range(6)]
    kc_sum = sum(kc)
    boiler = vessel & followed
    pot = vessel & ~followed
    cooled = 3.0 * n_open + 1.0
    base_k = kc_sum + jnp.where(grate, 0., cooled) + jnp.where(pot, Q.POT_CHARGE, 0.) + jnp.where(grate, Q.BED_CHARGE, 0.)
    kc, kc_sum, base_k, n_open, fuel_kg, heat_kg, own_draft, burns, cooled, stack = keep_apart(
        (kc, kc_sum, base_k, n_open, fuel_kg, heat_kg, own_draft, burns, cooled, stack))
    kc_, base_k_ = [k[..., None] for k in kc], base_k[..., None]
    ta = t_air                                                               # everything below is in C

    lit_ = burns[..., None]
    smoke_kg = (1 + fuel_kg[..., None]) * 1150.
    glow_k = (Q.SIGMA * Q.FACE * n_open * grate)[..., None]
    base_loss = base_k_ - kc_sum[..., None]
    boiler_ = boiler[..., None] * 300.
    kc_on = [k * (1. * solid[..., None]) for k in kc_]

    def spread_heat(T, blown, tsat_b, sweeps):
        """Each sweep, every block settles to the balance of what it makes, passes on and loses."""
        air = jnp.where(lit_, own_draft + blown, 0.)
        smoke, made = air * smoke_kg, air * heat_kg[..., None]
        still = base_k_ + smoke + 1e-6
        fixed = made + (base_loss + smoke) * ta

        def sweep(T, _):
            tk = T + 273.
            glow = glow_k * (tk * tk + tk0 * tk0) * (tk + tk0)
            boil = boiler_ * (T > tsat_b)
            up = fixed + sum(kc_on[d] * nb(T, d) for d in range(6)) + glow * ta + boil * tsat_b
            return jnp.where(solid[..., None], jnp.clip(up / (still + glow + boil), -60., 3000.), ta), glow
        T, glow = jax.lax.scan(sweep, T, None, length=sweeps)
        return T, (air, made, smoke, glow[-1])
    tk0 = ta + 273.

    # ================= relax everything together =================
    sgn = jnp.where(push0 < 0, -1., 1.)                                     # crews and pistons push the way the stream does
    stream = jnp.abs(push0)
    G_open = (Gri_p + Gro + Gai + Gao + Gbl + Gleak + gate.sum(0) + gate.sum(1))       # [NP, KF]
    # yield pressure of the weakest wall of each space: hoop stress is about ten times the pressure
    wall_pa = pr("strength") * 1e5 * (.1 + .9 * pr("toughness"))
    weakest = jnp.min(jnp.where(Z.T > 0, wall_pa.reshape(1, N), 9e6), 1)

    puff_g = gsum(aa[..., None] ** 2 * puff[..., None])
    steamy = Z.T @ boiler.reshape(N).astype(f32) > 0

    def speeds(t0_p, d_p):
        """Speed at which each group's drive and load balance; [NP, KM], along the way it is pushed."""
        d1 = drag1 + d_p
        held_up = load + jnp.maximum(-t0_p, 0.)
        give = stream + jnp.maximum(t0_p, 0.)
        top = jnp.sqrt(jnp.minimum((give + hand0) / jnp.maximum(d1, 1e-9), 1e4))

        def f(s):
            w = s * s
            return give + jnp.maximum(0., hand0 - hand1 * w) - held_up * w / (w + creep + 1e-9) - d1 * w - drag2 * w * w
        s = solve_up(f, jnp.zeros_like(top), top, BISECT + 4)
        return s * s

    def pressures(F, C, p_old):
        """Pressure at which what enters each fluid space equals what leaves it."""
        flows = (p_old[:, :, None] > p_old[:, None, :]) * gate               # [NP, from, to]
        rhs = F + jnp.einsum("pft,pf->pt", flows, p_old)
        lin = Gleak + slip_k + flows.sum(1) + flows.sum(2)

        def f(s):
            p = jnp.sinh(s) * 100.
            up = jnp.maximum(p, 0.)
            return (rhs - lin * p - (Gao + Gbl) * jnp.maximum(p - lift_pa, 0.) + (Gri_p + Gai) * (up - p)
                    - Gro * up + C / (Q.P0 + up))
        return jnp.sinh(solve_up(f, jnp.full_like(F, -7.6), jnp.full_like(F, 12.), BISECT + 4)) * 100.

    # Cylinders are few, so they are followed in a short list of their own; past CYL of them the rest stay still.
    who = jnp.argsort(~(piston & runs).reshape(N), stable=True)[:CYL]
    at_c = lambda x: x.reshape(N, -1)[who]
    M_c, Ain_c, Aout_c, beta_c, time_c = M[who], Ain[who], Aout[who], beta[who], timing.reshape(N)[who][:, None]
    sweep_c = (halfbore * aa).reshape(N)[who][:, None]                       # m3 swept per radian of the group
    in_g, out_g = M_c.T @ (Ain_c * sweep_c), M_c.T @ (Aout_c * sweep_c)       # [KM, KF]
    short_g = jnp.einsum("im,ik,ij->mkj", M_c, Aout_c * sweep_c, Ain_c)      # what fails to come in cannot go out
    sweep_g = out_g - in_g
    timed_g = M_c.T @ (beta_c * sweep_c * time_c)
    supply = (Gri_p + Gai + Gleak + Gro) * 9e4

    # kg/s of fresh air each fire gets per radian of each group (cylinders and turning paddles beside it) ...
    has_boiler = (Z * (boiler & solid).reshape(N)[:, None]).max(0)
    stale_k = jnp.maximum(wet_k, has_boiler)
    pushes = (halfbore * aa).reshape(N)[:, None] * M * (1 - Ain @ stale_k)[:, None]
    fans = (jnp.where(paddle & (Y == 1), .003 * arm, 0.) * aa).reshape(N)[:, None] * M
    mouths = Z * (1 - stale_k) * Q.PORT                                      # ... and per Pa in each fluid space
    air_w, air_p = 0., 0.
    for d in range(6):
        net = jnp.maximum(1.15 * fire_out[d] / tot_out.clip(1e-9) - fire_in[d] / tot_in.clip(1e-9), 0.).reshape(N)[:, None]
        mouth = (((pipe & along[d]) | (valve & (orient == d))) & n_grate[d]).reshape(N)[:, None]
        air_w = air_w + nb((net * pushes + n_grate[d].reshape(N)[:, None] * fans).reshape(*SHAPE, KM), d ^ 1)
        air_p = air_p + nb((mouth * mouths).reshape(*SHAPE, KF), d ^ 1)
    air_w, air_p = [(x * rho * grate[..., None]).reshape(N, -1) for x in (air_w, air_p)]

    def blow(w, p):
        return (air_w @ w.T + air_p @ jnp.maximum(p, 0.).T).reshape(*SHAPE, NP)

    def moved_fluid(w, p):
        need = w @ in_g                                                      # m3/s drawn from each space, [NP, KF]
        lack = jnp.where(p < 0, 1 - jnp.minimum(1., supply / jnp.maximum(need, 1e-9)), 0.)
        return need, w @ out_g - jnp.einsum("pm,mkj,pj->pk", w, short_g, lack)

    def fire_step(T, p, blown, sweeps):
        tsat = 1 / (1 / 373.15 - jnp.log1p(jnp.maximum(p, 0.) / Q.P0) * Q.STEAM_R / 2.26e6) - 273.15      # [NP, KF]
        tsat_b = (Z @ tsat.T).reshape(*SHAPE, NP)
        T, aux = spread_heat(T, blown, tsat_b, sweeps)
        boiled = boiler_ * jnp.maximum(T - tsat_b, 0.)
        # never boil more than the fire gives
        given = aux[1].sum((0, 1, 2)) * .9
        boilw = fsum(boiled) * jnp.minimum(1., given / jnp.maximum(boiled.sum((0, 1, 2)), 1e-6))[:, None]     # W, [NP, KF]
        return T, boilw, boilw / Q.LATENT * Q.STEAM_R * (tsat + 273.), aux    # last but one: Pa m3/s of steam

    lick_c, lick_from = lick.reshape(N)[who][:, None], lick_at.reshape(N)[who]

    def flame_push(T, fit):
        """N on each cylinder that breathes flame, before it has to hurry; [CYL, NP]."""
        T = T.reshape(N, NP)
        hot = T[lick_from]
        drop = jnp.maximum(hot - jnp.maximum(T[who], 60.), 0.) / (hot + 273.)
        return .5 * Q.BORE * .35 * Q.P0 * lick_c * drop * fit * runs.reshape(N)[who][:, None]

    def fluid_on_pistons(p, fit):
        """N along its own motion on each cylinder, [CYL, NP]. Fluid drives it forward only as well as its valves are
        timed; it resists being pumped in full."""
        gain = -(beta_c @ p.T)
        return .5 * Q.BORE * gain * jnp.where(gain > 0, time_c * fit, 1.)

    aa_c = at_c(aa)
    from_c = lambda x: (aa_c * x).T @ M_c                                     # [CYL, NP] forces -> [NP, KM] torques

    def coupled(state, _):
        w, p, T, fit, C, dw, ease = state
        need, put = moved_fluid(w, p)
        T, _, C, aux = fire_step(T, p, blow(w, p), HEAT_SWEEPS)
        p = jnp.minimum(pressures(put - need, C, p), weakest).clip(-9.5e4)
        force = fluid_on_pistons(p, fit)
        flame = flame_push(T, fit)
        rush = from_c(flame * aa_c / FLAME_U)                                # the flame needs time to cool
        up = jnp.maximum(p, 0.)
        # how far each pressure would move if the group's pistons swept faster
        give = 1 / (G_open + slip_k + C / (Q.P0 + up) ** 2)                  # Pa per m3/s
        give = jnp.where((p <= -9.4e4) | (p >= weakest), 0., give)           # held at a vacuum or at bursting point
        d_g = jnp.einsum("mk,pk->pm", sweep_g * jnp.where(steamy, timed_g, sweep_g), give)
        driven, braked = from_c(jnp.maximum(force, 0.) + flame), from_c(jnp.minimum(force, 0.))
        made = (up * C / (Q.P0 + up)).sum(-1) + FLAME_WORK * aux[1].sum((0, 1, 2))
        work, back = (driven * w - rush * w * w).sum(-1), -(braked * w).sum(-1)
        fit = jnp.clip(fit * jnp.clip((made + back + 1e-3) / (work + 1e-3), .5, 1.3), 0., 1.)
        store = .5 * inertia * w * w + spare
        lumpy = (jnp.maximum(force, 0.) + flame).T @ M_c * .6                          # J per stroke
        even = .6 + .4 * store / (store + .3 * lumpy + 1e-3)               # uneven strokes stall unless something carries them over
        w1 = speeds(driven * even + braked + d_g * w, d_g + puff_g + rush)
        # if a speed starts to swing back and forth, take shorter steps
        ease = jnp.where((w1 - w) * dw < 0, .5 * ease, jnp.minimum(1.3 * ease, 1.))
        return (w + ease * (w1 - w), p, T, fit, C, w1 - w, ease), jnp.max(jnp.abs(w1 - w) / (w1 + w + .02), -1)

    w0 = speeds(jnp.zeros((NP, KM)), puff_g * jnp.ones((NP, 1)))
    T0 = jnp.where((burns)[..., None], 700., jnp.where((near("grate") > 0)[..., None], 250., ta))
    T0 = jnp.where(solid[..., None], T0, ta)
    z_k = jnp.zeros((NP, KF))
    (w, p, T, fit, C, _, _), moved = jax.lax.scan(coupled, (w0, z_k, T0, jnp.ones(NP), z_k, 0. * w0, 0. * w0 + 1), None, length=OUTER)
    unsettled = moved[-1]

    # ================= read the meters =================
    u = aa[..., None] * (M @ w.T).reshape(*SHAPE, NP)                        # own speed of each block
    T, boilw, C, (air, made_w, smoke, glow) = fire_step(T, p, blow(w, p), 1)
    push_c = fluid_on_pistons(p, fit)
    lit_c = flame_push(T, fit) * jnp.maximum(1 - u.reshape(N, NP)[who] / FLAME_U, 0.)
    force = jnp.zeros((N, NP)).at[who].set(push_c + lit_c).reshape(*SHAPE, NP)
    hold = w / (w + creep + 1e-9)                                            # [NP, KM]
    hold_b = (M @ hold.T).reshape(*SHAPE, NP)
    p_stream = jnp.maximum(w * stream - w * w * gsum(aa[..., None] ** 2 * slope), 0.)
    p_hand = w * jnp.maximum(0., hand0 - hand1 * w)
    p_motor, p_pump = w * from_c(jnp.maximum(push_c, 0.) + lit_c), w * from_c(jnp.maximum(-push_c, 0.))
    # pistons can give no more than the steam made and the other pistons' pumping put in
    flame_w = jnp.minimum(FLAME_WORK * made_w.sum((0, 1, 2)), (w * from_c(lit_c)).sum(-1))
    expand = (jnp.maximum(p, 0) * C / (Q.P0 + jnp.maximum(p, 0))).sum(-1) + flame_w
    p_motor = p_motor * jnp.minimum(1., (expand + p_pump.sum(-1)) / jnp.maximum(p_motor.sum(-1), 1e-6))[:, None]
    p_in = p_stream + p_hand + p_motor
    tool_w = tool_p * u * hold_b                                             # W into each tool
    rub_w = gsum((take - tool_p) * u * hold_b + visc[..., None] * u * u + churn * u ** 3 + puff[..., None] * u * u)
    asked = gsum(tool_w) + p_pump
    fair = jnp.minimum(1., jnp.maximum(p_in - rub_w, 0.) / jnp.maximum(asked, 1e-6))        # [NP, KM], 1 when settled
    # over the whole machine, tools cannot do more than streams, crews and steam put in, whatever goes round inside
    outside = p_stream.sum(-1) + p_hand.sum(-1) + jnp.minimum(expand, p_motor.sum(-1))
    fair = fair * jnp.minimum(1., .99 * outside / jnp.maximum((gsum(tool_w) * fair).sum(-1), 1e-6))[:, None]
    fair_b = (M @ fair.T).reshape(*SHAPE, NP)
    tool_w = tool_w * fair_b

    hard = pr("hardness")
    bite = lambda at: jnp.clip(hard / (hard + at) * 1.15, 0, 1)[..., None]
    fed = nb_any(screw & runs)                                               # a turning screw keeps the work coming
    keep = (.72 + .2 * fed)[..., None]
    spring_near = near("spring") > 0
    fall = 1.4 * jnp.sqrt(g / 9.8) * jnp.where(spring_near, 1.6, 1.)
    blow_j = m_head * g * .4
    strike = (blow_j / (blow_j + 15.))[..., None] / (1 + (u / fall[..., None]) ** 4) * keep * bite(1.5)
    anvil = (n_is("plate")[3] | n_is("stone")[3])[..., None]
    hot_work = 1 + 2 * jax.nn.sigmoid((nb(T, 3) - 500.) / 80.)               # glowing stock gives way more easily
    x = u / 8.
    grind = 2 * x / (1 + x * x) * keep * bite(2.)
    whirl = (u / 22.) ** 2 / (1 + (u / 22.) ** 2)
    xb = u / 3.
    slice_ = jnp.minimum(1., 2 * xb / (1 + xb * xb)) * keep * bite(1.5)
    xd = u / 8.
    wind = .9 * jnp.minimum(1., 1.3 / (1 + .3 * xd ** 4))
    raise_ = .7 / (1 + (u / 12.) ** 4)
    H, B, S_, D_ = hammer[..., None], blade[..., None], stone[..., None], drum[..., None]
    tot = lambda x: x.sum((0, 1, 2))
    up_q = Gao * jnp.maximum(p - lift_pa, 0.)
    piped = (1000. * g * Hout * wet * up_q).sum(-1)
    piped = jnp.minimum(piped, jnp.minimum((p_pump * fair).sum(-1), jnp.maximum(.99 * outside - gsum(tool_w).sum(-1), 0.)))
    # heat: what the room gets is what leaves warm faces; open flames mostly heat the sky
    over = jnp.maximum(T - ta, 0.)
    grate_ = grate[..., None]
    faces = jnp.where(grate_, 0., cooled[..., None]) * over
    room = faces * .8 * solid[..., None] + glow * over * .25
    bed = (grate_ * burns[..., None]) * Q.BED_CHARGE * over
    potq = pot[..., None] * Q.POT_CHARGE * over
    fire_w, flue_w = tot(made_w), tot(smoke * over)
    gone = tot(faces) + tot(glow * over) + tot(bed) + tot(potq) + boilw.sum(-1) + flue_w + flame_w
    true = jnp.minimum(1., fire_w / jnp.maximum(gone, 1e-6))
    lit = fire_w > 1.
    warm_w = tot(room) * true * lit
    melted = lambda q: q / (Q.CHARGE_CP * jnp.maximum(over, 50.) + Q.CHARGE_FUSE) * (over > 50.)     # kg/s
    smelt_kg = (tot(melted(bed)) + tot(melted(potq))) * true * lit
    smelt_w = (tot(bed) + tot(potq)) * true * lit
    crush_w = tot(tool_w * (H * ~anvil * strike + S_ * (1 - whirl) * grind))
    press_w0 = tool_w * H * anvil * strike
    spin_w = tot(tool_w * S_ * whirl * .6)
    cut_w = tot(tool_w * B * slice_)
    haul_w = tot(tool_w * D_ * wind)
    lift_w = tot(tool_w * wet_screw[..., None] * raise_) + piped
    useful = jnp.stack([crush_w, cut_w, lift_w, warm_w, smelt_w, haul_w, tot(press_w0), spin_w], -1)
    t_wk = lambda watts, mj: watts * Q.WORK_S / 1e6 / mj
    effect = jnp.stack([t_wk(crush_w, 60.), t_wk(cut_w, 15.), lift_w * Q.WORK_S / (1000. * g) / 1000., warm_w / 1000.,
                        smelt_kg * Q.WORK_S / 1000., haul_w / 1000., t_wk(tot(press_w0 * hot_work), 40.),
                        t_wk(spin_w, 300.)], -1)
    charge_t = jnp.maximum(jnp.max(jnp.where(burns[..., None], .95 * T, -99.), (0, 1, 2)),
                           jnp.max(jnp.where(pot[..., None], T, -99.), (0, 1, 2)))
    temp = jnp.maximum(charge_t, ta)
    fuel = tot(air * fuel_kg[..., None]) * Q.WORK_S

    # ================= loads, wear, bursting =================
    # drive passes from block to block along the way the labels came; add it up from the far ends
    way = (M @ sgn.T).reshape(*SHAPE, NP) * jnp.sign(af)[..., None]
    own = (way * t0 - slope * u + hands[..., None] * Q.PUSH_N * share * jnp.maximum(1 - u / Q.WALK, 0.) + force
           - (take * hold_b + visc[..., None] * u + churn * u * u + puff[..., None] * u)) * aa[..., None]
    child = [(nb(via, d, -1) == (d ^ 1))[..., None] & runs[..., None] for d in range(6)]

    def gather(S, _):
        return own + sum(jnp.where(child[d], nb(S, d), 0.) for d in range(6)), None
    S, _ = jax.lax.scan(gather, own, None, length=12)
    pull = jnp.abs(jnp.where((via >= 0)[..., None], S, 0.))
    for d in range(6):
        pull = jnp.maximum(pull, jnp.where(child[d], jnp.abs(nb(S, d)), 0.))
    pull = pull / jnp.maximum(aa, 1e-6)[..., None] * runs[..., None]
    t_hi = T.max(-1)
    t_bar = jnp.where(grate, .5 * t_hi, t_hi)                                # the draught cools the bars
    soft = jnp.clip(1.1 - .8 * jnp.maximum(t_bar, 20.) / jnp.maximum(pr("melt"), 50.), .05, 1.)
    carry = jnp.maximum(tab(Q.CARRY) * pr("strength") * soft * (.05 + .95 * firm ** 2), 1e-3)
    fling = pr("density") * (u.max(-1) * rad * rot) ** 2 / (jnp.maximum(pr("strength") * (.2 + pr("toughness")), .01) * 3e5)
    strain = jnp.where(runs, jnp.maximum(pull.max(-1) / carry, fling), 0.)
    p_b = (Z @ p.T).reshape(*SHAPE, NP) + jnp.where(piston[..., None], jnp.abs(force) / Q.BORE, 0.)
    tight_r = jnp.where(solid, p_b.max(-1) / jnp.maximum(wall_pa * soft, 1.), 0.)
    burst = 1 - jnp.prod(1 - .9 * tight_r ** 4 / (1 + tight_r ** 4) * (tight_r > .02))
    fuel_bin = jnp.zeros(SHAPE, bool)
    for d in range(6):
        fuel_bin = fuel_bin | nb(grate & (orient == (d ^ 1)), d, False)
    chars = jnp.where(solid & ~fuel_bin, jnp.clip((t_bar - pr("ignite")) / 100., 0., 3.), 0.)
    sag = jnp.where(solid, jnp.clip((t_bar / jnp.maximum(pr("melt"), 1.) - .85) / .15, 0., 1.), 0.)
    works = jnp.where(runs & (u.max(-1) > .02), 1., 0.)
    edge = (hammer | blade | stone) * .012 / (.3 + hard) * (1 + (1 - pr("toughness")) * hammer)
    wear = 1 / 1500. + jnp.sum(works * (.0004 + edge + .02 * (strain / .5) ** 3) + .12 * chars + .5 * sag ** 2) + .1 * burst
    life = jnp.clip(1 / wear, 1., 5000.)
    norm = effect / jnp.asarray([1., 2., 5., 5., .3, .5, 1., .1])
    score = norm.sum(-1)
    does = score.max() > 2e-3
    ok = all_up & (strain.max() < 1.) & (sag.max() < 1.) & (burst < .6) & does
    best = jnp.argmax(outside * 1e-6 + score)
    spin_u = jnp.where(rot | crank | blade_spun, u[..., best], u[..., best] / Q.THROW)
    spin_u = jnp.where(blade_spun, spin_u / Q.BLADE_R, jnp.where(gripped, u[..., best] / Q.CRANK_ARM, spin_u))
    omega = jnp.sign(af) * spin_u * (M @ sgn[best]).reshape(SHAPE)
    slot = (mat.reshape(-1, 1) == jnp.arange(K.N_MATS)).astype(f32)
    bill = (mass * (part > 0)).reshape(-1) @ slot
    fin = lambda x: jnp.nan_to_num(x, nan=0., posinf=0., neginf=0.)
    prof = Profile(effect=fin(jnp.maximum(effect, 0.)), temp=fin(temp), fuel=fin(fuel),
                   crew=jnp.minimum((hands).sum(), CREW_MAX), mass=fin(bill), life=fin(life), burst=fin(jnp.clip(burst, 0, 1)),
                   power=fin(outside), omega=fin(jnp.clip(omega, -500., 500.)), ok=ok)
    worked = crush_w + cut_w + haul_w + spin_w + tot(press_w0) + lift_w - piped
    led = Ledger(water_wind=p_stream.sum(-1), crew=p_hand.sum(-1), steam=jnp.minimum(expand, p_motor.sum(-1)),
                 pumped=p_pump.sum(-1), useful=useful, lost=rub_w.sum(-1) + gsum(tool_w).sum(-1) - worked,
                 fire=fire_w, flue=flue_w, to_steam=boilw.sum(-1), speed=u, heat=T, pressure=p_b, strain=strain,
                 group=gid.reshape(SHAPE), space=fid3, unsettled=unsettled, trimmed=(asked * (1 - fair)).sum(-1),
                 trimmed_heat=jnp.maximum(gone - fire_w, 0.) * lit)
    return prof, led


def nb_any(m):
    return jnp.any(jnp.stack([nb(m, d, False) for d in range(6)]), 0)


_PROBES = np.asarray(PROBES, np.float32)


def evaluate(design, mats, causes) -> Profile:
    """One design in, one profile out, for all of names.PROBES. vmap over `design`."""
    return _measure(design.part, design.orient, design.mat, mats.props, causes, jnp.asarray(_PROBES))[0]


def evaluate_full(design, mats, causes, probes=None):
    """-> (Profile, Ledger). `probes` may replace names.PROBES with any 8 rows of (water, wind, air temperature)."""
    return _measure(design.part, design.orient, design.mat, mats.props, causes,
                    jnp.asarray(_PROBES) if probes is None else probes)
