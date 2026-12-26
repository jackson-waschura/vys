"""The workshop: what a pile of parts does when water, wind, hands and fire act on it.

Nothing here knows what a mill or an engine is. Four small physical systems are solved together:

  motion   Neighbouring parts that must move together form one train. Every part in a train turns (or strokes) at a
           fixed ratio to the others. A train settles where the pushes on it equal the drags on it.
  water    Vessels, pipes and pistons that open into each other share one pressure. Valves part them.
  heat     A grate burns as fast as air reaches it and is as hot as its losses allow.
  strength Torque, weight, pressure and heat are compared with what the material can bear.

Speeds are in rad/s; a part that goes back and forth has a cycle rate in rad/s too (one stroke pair per 2 pi).
One block is 1 m. A week's work lasts as long as what drives it: streams and fires run day and night, people push for
60 hours (WORK_S), and a machine driven by both falls in between. Fuel, warmth and charge are counted the same way, so
they add up. Haul is the pull while it runs. Frequent words: e = acting part slot, b = block, g = grate slot, v = valve
slot, p = probe.
"""
import jax
import jax.numpy as jnp
import numpy as np

from ..core import config as K
from ..core.names import E as FX, N_PARTS, PART, PROBES, P as PR
from ..core.state import Causes, Design, Mats, Profile
from ..core.struct import struct
from . import parts as Q

NB_ = K.N_BLOCKS
WEEK, WORK_S = 604800., 216000.
N_ACT, N_GRATE, N_VALVE = 24, 6, 6

XYZ = np.stack(np.meshgrid(*[np.arange(n) for n in K.DESIGN_SHAPE], indexing="ij"), -1).reshape(-1, 3)
_DIR = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])  # same order as ORIENTS
DAX = np.repeat(np.arange(3), 2)


def _neighbours():
    q = XYZ[:, None] + _DIR[None]
    inside = ((q >= 0) & (q < np.array(K.DESIGN_SHAPE))).all(-1)
    return np.where(inside, q[..., 0] * 20 + q[..., 1] * 4 + q[..., 2], NB_).astype(np.int32)


NBR = _neighbours()                     # [120, 6], 120 = outside
INSIDE = NBR < NB_
_STEP = [20, -20, 4, -4, 1, -1]            # flat index of the neighbour in each direction
NBR1 = np.concatenate([NBR, np.full((1, 6), NB_, np.int32)])
_Y = XYZ[:, 1]
_GROUND = (NBR == NB_) & (_Y[:, None] == 0) & (np.arange(6) == 3)   # that side rests on the ground
_PROBE = np.array(PROBES, np.float32)

_pad = lambda x, v=0: jnp.concatenate([x, jnp.full((1, *x.shape[1:]), v, x.dtype)])
_i = PART


def _shift(x, d):
    """The value at each block's neighbour in direction d, by sliding the flat array. Rows wrap at the bench edge,
    so the caller masks with INSIDE or with links, which never cross it."""
    k = _STEP[d]
    z = jnp.zeros_like(x[:abs(k)])
    return jnp.concatenate([x[k:], z]) if k > 0 else jnp.concatenate([z, x[:k]])


def _nb(x, fill=0):
    """[120] -> [120, 6] value at each neighbour, `fill` outside the bench."""
    return jnp.where(INSIDE, jnp.stack([_shift(x, d) for d in range(6)], 1), jnp.asarray(fill, x.dtype))


def _together(link, ratio=None, rounds=6):
    """Label blocks that are linked. link[b, d]: b is joined to its neighbour in direction d.
    -> label [120] (lowest block index in the group), g [120] with speed_b = g_b * speed_label, unsettled [120]."""
    on = (link & INSIDE).T                                            # [6, 120], long rows run fast
    rt = None if ratio is None else ratio.T

    def spread(_, now):
        lab, g = now
        for d in range(6):
            nl = jnp.where(on[d], _shift(lab, d), NB_)
            if rt is not None:
                g = jnp.where(nl < lab, rt[d] * _shift(g, d), g)
            lab = jnp.minimum(lab, nl)
        if rt is not None:                                            # leap to where the label itself points
            g = g * g[lab]
        return lab[lab], g
    lab, g = jax.lax.fori_loop(0, rounds, spread, (jnp.arange(NB_, dtype=jnp.int32), jnp.ones(NB_)))
    off = jnp.zeros(NB_, bool)
    for d in range(6):
        off = off | (on[d] & (_shift(lab, d) != lab))
        if rt is not None:
            off = off | (on[d] & (jnp.abs(rt[d] * _shift(g, d) - g) > 1e-3 * jnp.abs(g)))
    return lab, g, off


def _axes(part, orient):
    """Which way each block turns or slides. Hands and cranks adapt to what they are fixed to."""
    ax = orient // 2
    isp = lambda n: part == _i[n]
    rot, sli = jnp.asarray(Q.ROTOR)[part], jnp.asarray(Q.SLIDER)[part]
    handle, crank, blade, weight = isp("handle"), isp("crank"), isp("blade"), isp("weight")
    sax = jnp.where(weight, 1, ax)                                   # a weight only rises and falls
    npart = _nb(part)
    nrot, nsli, nax, nsax = _nb(rot), _nb(sli), _nb(ax), _nb(sax)
    nhand, ncrank, nblade = npart == _i["handle"], npart == _i["crank"], npart == _i["blade"]
    inrot = nrot & (nax == DAX)                                      # neighbour turns about the line joining us
    # crank: slides along orient, turns about whichever cross axis has a turning part (or a hand) on it
    cs = (inrot * 4 + (nblade & (nax == DAX)) * 3 + nhand * 2 + (DAX == 2) * 1.) * (DAX != ax[:, None])
    cax = jnp.asarray(DAX)[jnp.argmax(cs, -1)]
    insli = (nsli | ncrank) & (nsax == DAX)                          # neighbour slides along the line joining us
    incrank = ncrank & (_nb(cax) == DAX)
    own = DAX == ax[:, None]
    # blade: turns with a turning neighbour on its axis, else is pushed by a sliding one
    bturn = ((inrot | incrank) & own).any(-1)
    bslide = blade & ~bturn & (insli & own).any(-1)
    nbs = _nb(bslide) & nblade & (nax == DAX)
    nbt = _nb(blade & ~bslide) & (nax == DAX)
    r_mate, s_mate = inrot | incrank | nbt, insli | nbs
    hs = jnp.maximum(r_mate * 6., s_mate * (4. - 3. * (npart == _i["beam"]))) * (1 + .5 * own)
    hd = jnp.argmax(hs, -1)
    hslide = handle & (hs.max(-1) > 0) & ~r_mate[np.arange(NB_), hd]
    hax = jnp.asarray(DAX)[hd]
    turns = rot | crank | (blade & ~bslide) | (handle & ~hslide)
    slides = sli | crank | bslide | hslide
    tax = jnp.where(crank, cax, jnp.where(handle, hax, ax))
    lax_ = jnp.where(handle, hax, sax)
    return turns, tax, slides, lax_


def _trains(part, turns, tax, slides, sax):
    """Join blocks into trains. Ratio r[b, d]: speed_b = r * speed_neighbour."""
    np_, nt, nta, ns, nsa = (_nb(a) for a in (part, turns, tax, slides, sax))
    t, ta, s, sa, pb = turns[:, None], tax[:, None], slides[:, None], sax[:, None], part[:, None]
    coax = t & nt & (ta == DAX) & (nta == DAX)
    push = s & ns & (sa == DAX) & (nsa == DAX)
    both = t & nt
    tooth, rad = jnp.asarray(Q.TOOTHED), jnp.asarray(Q.TOOTH_R)
    teeth = both & tooth[pb] & tooth[np_]
    ratio = rad[np_] / rad[pb]
    side = teeth & (ta == nta) & (ta != DAX)
    bevel = teeth & (ta != nta) & ((ta == DAX) | (nta == DAX))
    w, r = pb == _i["wheel"], jnp.asarray(Q.RIM)
    rim = both & (ta == nta) & (ta != DAX) & ((w & r[np_]) | ((np_ == _i["wheel"]) & r[pb]))
    link = coax | push | side | bevel | rim
    r = jnp.where(side, -ratio, jnp.where(bevel, ratio, 1.))
    lab, g, jam = _together(link, r)
    return lab, g, jam, (side | bevel).sum(-1), (rim & ~w).any(-1)


def _lanes(part):
    """How much of the free river and wind speed reaches each block. Things upstream take or block it. Wind squeezes a
    little past a wall beside it. A river cannot go round: dam some of its four lanes and the open ones run faster, just
    enough to carry the same power."""
    a = part.reshape(K.DESIGN_SHAPE)
    wall, thin = jnp.asarray(Q.WALL)[a], (a > 0)
    keep = jnp.where(a == _i["paddle"], np.log(.72), jnp.where(wall, np.log(.08), jnp.where(thin, np.log(.9), 0.)))
    cum = jnp.cumsum(keep, 0) - keep
    plate = (a == _i["plate"]).astype(jnp.float32)
    side = jnp.pad(plate, ((1, 0), (0, 0), (1, 1)))       # plates level with or one step upstream, in the lanes beside
    side = jnp.maximum(side[1:], side[:-1])
    race = 1 + .1 * (side[..., 2:] + side[..., :-2])
    dammed = jnp.cumsum(wall[:, 0], 0) > 0                                 # [x, z] a wall here or upstream
    river = (4 / jnp.maximum(4 - dammed.sum(-1), 1.)) ** (1 / 3)
    return (jnp.exp(cum) * race.at[:, 0].set(river[:, None])).reshape(-1)


# paddles: (drag coefficient, tip speed at no load / flow speed), rows water then wind, columns x, y, z axle
_CK = np.array([[1.9, .9, 2.0], [2.3, 1.0, .8]], np.float32)
_TIP = np.array([[2., 1., 1.], [3., 1., 1.]], np.float32)
_FILL = .3            # loads bite fully only once they move at about this share of their proper speed

_BED = .0008          # m3/s of air through a fire bed per sqrt(Pa)
_FAN = .0030          # m3/s of air into a fire per m/s of wind on it
_AIR0 = .0075         # m3/s a fire draws by itself
_AIRMAX = .08         # m3/s where the bed starts to choke
_STEAM = 6e-6         # kg/m3 of steam per Pa
_SLIP = np.array([2e-8, 1e-7])   # kg/s per Pa that slips past a piston, and past the thread of a steam-fed screw, if
                                 # they are made of stuff that holds nothing
_LATENT = 2.6e6       # J/kg to boil and heat feed water
_CONDENSE = 1.25      # steam drawn per steam that pushes; the rest condenses on cold walls

UNIT = np.array([.02, .05, .1, .5, .05, .004, .02, .001], np.float32)   # the least output worth noticing
PER_KG = np.array([5e4, 1.2e4, 1, 1, 1, 1, 4e4, 6e5], np.float32)       # J per kg worked


def measure(design: Design, mats: Mats, causes: Causes):
    """-> (Profile, dict of internal figures for tests and drawings)."""
    part = jnp.clip(design.part.reshape(-1), 0, N_PARTS - 1)
    orient = jnp.clip(design.orient.reshape(-1), 0, 5)
    mat = jnp.clip(design.mat.reshape(-1), 0, K.N_MATS - 1)
    full = part > 0
    unmade = (full & ~mats.alive[mat]).any()
    nfull = _nb(full)

    # --- what stands and what falls off
    lab, _, _ = _together(full[:, None] & nfull)
    foot = (lab[:, None] == jnp.where(full & (_Y == 0), lab, -1)[_Y == 0]).any(-1)
    loose = (full & ~foot).any()
    prop = mats.props[mat] * full[:, None]
    vol = jnp.asarray(Q.TABLE)[part]
    mass_b = vol[:, 0] * prop[:, PR["density"]]
    part = jnp.where(foot, part, 0)
    full = part > 0
    grav, air = causes.gravity, jnp.maximum(causes.air, .05)
    press0 = 1e5 * air / 1.2                                          # outside air pressure, Pa
    col = (mass_b * full).reshape(K.DESIGN_SHAPE)
    over = (jnp.cumsum(col[:, ::-1], 1)[:, ::-1]).reshape(-1)         # weight of the column from here up
    strength, tough = jnp.maximum(prop[:, PR["strength"]], .01), prop[:, PR["toughness"]]
    hard, conduct, tight = prop[:, PR["hardness"]], prop[:, PR["conduct"]], prop[:, PR["tight"]]
    # What yields to a thumb makes a poor axle or tooth, however well it holds a steady pull. Cloth sails are fine.
    firm = jnp.clip((hard - .8) / 1.2, 0., 1.)
    firm = jnp.where(jnp.asarray(Q.LIMP)[part], 1., .03 + .97 * firm ** 2)
    squash = jnp.where(full, over * grav / (vol[:, 2] * strength * 1e6), 0.).max()

    # --- trains
    turns, tax, slides, sax = _axes(part, orient)
    mlab, gear, jam_b, mesh_b, on_rim = _trains(part, turns, tax, slides, sax)
    moves = turns | slides
    npart = _nb(part)

    # --- acting parts
    rolls = (part == _i["wheel"]) & (_Y == 0) & (tax != 1)
    act = jnp.asarray(Q.ACT)[part] * ((part != _i["wheel"]) | rolls)
    rank, el = jax.lax.top_k(act * 128 + (127 - jnp.arange(NB_)) * (act > 0), N_ACT)
    on = rank > 0
    ep, eg, elab, ey, eax = part[el], gear[el], mlab[el], jnp.asarray(_Y)[el], tax[el]
    esax = sax[el]
    is_ = lambda n: on & (ep == _i[n])
    C = ((mlab[None] == elab[:, None]) & moves[None] & on[:, None]).astype(jnp.float32)      # [e, b] same train
    S = C[:, el] * on                                                                         # [e, e]
    ag = jnp.abs(eg)
    abg = jnp.abs(gear)
    jam = (C @ jam_b.astype(jnp.float32)) > 0
    mesh = .96 ** (.5 * (C @ mesh_b.astype(jnp.float32)))
    steady = (jnp.asarray(Q.FRAME)[npart].any(-1) | (_Y == 0)) & full
    mu = .12 / (1 + .15 * hard) * jnp.where(steady, 1., 1.8)
    lie = jnp.where(slides & (sax != 1), .6, .3)
    drag_b = mu * mass_b * grav * jnp.where(turns, .04, lie * STROKE_ARM)
    drag = C @ (drag_b * abg)
    inertia = C @ (.5 * mass_b * vol[:, 1] ** 2 * abg ** 2)
    has_crank = (C @ (part == _i["crank"]).astype(jnp.float32)) > 0
    weak = (C * (1 / (jnp.maximum(abg, 1e-6) * strength * firm * 1e6 * vol[:, 3]))).max(-1)          # 1 / breaking torque

    # --- rooms of fluid
    dax = DAX[None]
    openb = jnp.asarray(Q.FLUID)[part][:, None] & ((part[:, None] != _i["pipe"]) | (orient[:, None] // 2 == dax))
    nopen = jnp.stack([_shift(openb[:, d ^ 1], d) for d in range(6)], 1) & INSIDE
    flab, _, _ = _together(openb & nopen)
    fluid = jnp.asarray(Q.FLUID)[part]
    flab = jnp.where(fluid, flab, -1)
    heated_face = (part[:, None] == _i["vessel"]) & (npart == _i["grate"])                    # [b, d]
    hot = heated_face.any(-1)
    pipe_end = (part[:, None] == _i["pipe"]) & openb
    vent_b = (pipe_end & ((npart == 0) | (npart == _i["grate"])) & ~_GROUND).any(-1)
    vk, vb = jax.lax.top_k(jnp.where(part == _i["valve"], 200 - jnp.arange(NB_), 0), N_VALVE)
    von = vk > 0
    vd = orient[vb]
    vto, vfrom = jnp.asarray(NBR1)[vb, vd], jnp.asarray(NBR1)[vb, vd ^ 1]
    fl1, op1, pt1 = _pad(flab, -1), _pad(openb), _pad(part)
    vout = jnp.where(von & op1[vto, vd ^ 1], fl1[vto], -2)            # room a valve opens into, -2 none
    vin = jnp.where(von & op1[vfrom, vd], fl1[vfrom], -2)             # room it draws from
    vair_in, vair_out = von & (vin < 0) & (pt1[vfrom] == 0), von & (vout < 0) & (pt1[vto] == 0)
    vfire = jnp.where(von & (pt1[vto] == _i["grate"]), vto, -3)
    vy = jnp.asarray(_Y)[vb]

    piston = is_("piston")
    room = jnp.where(piston, flab[el], -5)
    in_room = room[:, None] == flab                                                          # [e, b]
    feeds, drains = vout == room[:, None], vin == room[:, None]                               # [e, v]
    hot_in = ((vin[:, None] == flab) & hot & (vin[:, None] >= 0)).any(-1)
    own_steam = (in_room & hot).any(-1)
    via = feeds & hot_in
    supply = jnp.where(own_steam, room, jnp.where(via.any(-1), vin[jnp.argmax(via, -1)], -5))
    # steam also turns a screw it is let in at the end of
    boils = jnp.zeros(NB_ + 1, bool).at[jnp.where(hot, flab, NB_)].set(True)[:NB_]
    fed_by = jnp.where(nopen, _nb(flab, -1), -1)                                             # [b, d] room open towards b
    fed_by = jnp.where((fed_by >= 0) & boils[fed_by], fed_by, -1)
    thread = jnp.where(DAX == tax[:, None], fed_by, -1).max(-1)
    supply = jnp.where(is_("screw"), thread[el], supply)
    steam = supply >= 0
    expander = steam & is_("screw")
    sweep = jnp.where(piston, Q.CYLINDER, jnp.where(expander, .6 * Q.CYLINDER, 0.)) / (2 * np.pi)   # m3 per radian
    grip = jnp.where(piston, jnp.where(own_steam, jnp.where((drains & vair_out).any(-1), .5, .15), .9), .7)
    same = ((supply[:, None] == supply) & steam[:, None] & steam).astype(jnp.float32)         # [e, e] on one boiler
    in_sup = supply[:, None] == flab
    vsup = (vin == supply[:, None]) & steam[:, None]
    leak = in_sup @ (2.5e-8 * (1.02 - tight) + 1e-6 * vent_b) + vsup @ (2.5e-8 * (1.02 - tight[vb]))
    hold = strength * 1e6 * (.05 + .95 * tough) / 25                                         # bursting pressure, Pa
    leak = leak + same @ (((steam & piston) * _SLIP[0] + expander * _SLIP[1]) * (1.02 - tight[el]))
    pmax = jnp.where(in_sup | in_room, hold, 1e9).min(-1)

    # --- grates
    gk, gb = jax.lax.top_k(jnp.where(part == _i["grate"], 200 - jnp.arange(NB_), 0), N_GRATE)
    gon = gk > 0
    gn = jnp.asarray(NBR)[gb]                                                                # [g, 6]
    gp = pt1[gn]
    prop1 = _pad(prop)
    gprop = prop1[gn]
    lump = (gp == _i["weight"]) * gprop[..., PR["energy"]] * (gprop[..., PR["energy"]] > 2)  # a heap of fuel beside it
    energy = jnp.where(lump.max(-1) > 0, lump.max(-1), mats.props[K.WOOD, PR["energy"]])
    burns = gon & (energy > .5)
    gcon = gprop[..., PR["conduct"]]
    up_pipe = ((part == _i["pipe"]) & (orient // 2 == 1)).reshape(K.DESIGN_SHAPE).astype(jnp.float32)
    flue_n = jnp.zeros(K.DESIGN_SHAPE)
    for _ in range(4):                                                                       # blocks of pipe standing on it
        flue_n = jnp.pad((up_pipe * (1 + flue_n))[:, 1:], ((0, 0), (0, 1), (0, 0)))
    draw = jnp.sqrt((1 + 1.5 * flue_n.reshape(-1)[gb]) * grav / 9.8)                           # a tall flue draws harder
    gves, gpla = gp == _i["vessel"], gp == _i["plate"]
    groom = fl1[gn]
    boiler = gves & (groom[..., None] == jnp.where(steam, supply, -9)).any(-1)               # [g, 6]
    # a heated room that also reaches water drives it out as steam and draws it in as it cools: a pump with no moving part
    wet_b = ((part == _i["pipe"]) | (part == _i["piston"])) & (_Y == 0)
    vwet = von & (vy == 0) & (vin < 0) | ((vin[:, None] == flab) & wet_b).any(-1)
    top_v = jnp.maximum(vy, jnp.where(vout[:, None] == flab, _Y, 0).max(-1))                 # how high a valve delivers
    hold_w = jnp.array([.08, .55, .9])                                                       # water kept, by one-way ends
    rm = jnp.where(gves & ~boiler, groom, -7)[..., None]                                     # [g, 6, 1]
    r_in, r_out = (rm == vout), (rm == vin)
    r_wet = ((rm == flab) & wet_b).any(-1) | (r_in & vwet).any(-1)
    pulse = gves & ~boiler & r_wet
    r_keep = hold_w[jnp.minimum(r_in.any(-1).astype(jnp.int32) + r_out.any(-1), 2)]
    r_top = jnp.maximum(jnp.where(rm == flab, _Y, 0).max(-1), jnp.where(r_out, top_v, 0).max(-1)) + 1.
    boiler = boiler | pulse
    ground = jnp.asarray(_GROUND)[gb]
    bare = (gp == 0) & ~ground
    area = (bare * .06 + ((gp > 0) & ~gves & ~gpla) * .03).sum(-1)                           # glowing face seen, m2
    u_wall = jnp.where(gpla, .4 + 8 * gcon, 0.).sum(-1)
    u_lost = ground.sum(-1) + .8
    u_pot = jnp.where(gves & ~boiler, .4 + 6 * gcon, 0.).sum(-1)
    u_charge = jnp.where(gves & ~boiler, 3 + 7 * gcon, 0.).sum(-1)
    u_boil = jnp.where(boiler, 14 + 22 * gcon, 0.)
    H = ((groom[None] == supply[:, None, None]) * steam[:, None, None] * u_boil * burns[:, None]).sum(-1)   # [e, g] W/K
    excess = 1.25 + .12 * area / .06                                                          # an open fire wastes air

    # blown air: what a piston or a turning paddle beside a grate gives it
    touch = (gn[None] == el[:, None, None]).any(-1) & gon                                    # [e, g] e is beside g
    nozzle = ((pipe_end[:, :, None] & (jnp.asarray(NBR)[:, :, None] == jnp.where(gon, gb, -4))).any(1))   # [b, g]
    jet = (in_room.astype(jnp.float32) @ nozzle.astype(jnp.float32)) > 0
    vjet = (drains[:, :, None] & (vfire[:, None] == jnp.where(gon, gb, -4))).any(1)
    outlet = piston[:, None] & ~steam[:, None] & ((touch & piston[:, None]) | jet | vjet)
    bellows = outlet.any(-1)
    one_way = (feeds & vair_in[None]).any(-1).astype(jnp.float32) + vjet.any(-1)
    puff = jnp.where(one_way > 1, .95, jnp.where(one_way > 0, .85, .5))
    share = outlet / jnp.maximum(outlet.sum(-1, keepdims=True), 1)
    fan = touch & is_("paddle")[:, None]

    # water a piston can reach and how high it takes it
    wet = piston & ~steam & ~bellows & ((in_room & wet_b).any(-1) | (feeds & vwet).any(-1))
    top = jnp.maximum(jnp.where(in_room, _Y, 0).max(-1), jnp.where(drains, top_v, 0).max(-1)) + 1.
    ways = jnp.minimum(feeds.any(-1).astype(jnp.int32) + drains.any(-1), 2)
    hold_w = hold_w[ways]

    # --- the river and the wind at each acting part, per probe
    lane = _lanes(part)[el]
    flow, wind, warmth = (jnp.asarray(_PROBE[:, i])[:, None] for i in range(3))
    liquid = (warmth[:, 0] > 0).astype(jnp.float32)
    paddle = is_("paddle")
    river = ey == 0
    airy = ey >= 2
    fluid_v = jnp.where(river, flow * liquid[:, None], jnp.where(airy, wind, 0.)) * lane * paddle      # [p, e]
    inwater = river & (liquid[:, None] > 0) & (flow >= 0)
    rho = jnp.where(inwater, 1000., air)
    med = jnp.where(river, 0, 1)
    tip = jnp.asarray(_TIP)[med, eax]
    radius = jnp.where(on_rim[el], 1., Q.R_WHEEL)
    push = .5 * rho * jnp.where(river, .7, 1.) * jnp.asarray(_CK)[med, eax] * radius / tip * paddle     # [p, e]
    # paddles still in dry air at the river's edge when it is frozen: they turn in air
    sgn = jnp.where(orient[el] % 2 == 0, 1., -1.)
    sgn = jnp.where(river & (eax == 2), 1., sgn)                       # the river pushes the bottom of a wheel
    lean = (push * fluid_v ** 2 * sgn * eg) @ S
    way = jnp.where(lean < 0, -1., 1.)                                 # direction the train turns
    vdir = fluid_v * sgn * jnp.sign(eg) * way                          # flow along (+) or against (-) that direction
    arm = radius / tip

    # --- loads: torque = tc * bite(x) + c0 + q w^2, x = speed / proper speed
    m_e, h_e = mass_b[el], hard[el]
    ahead = pt1[jnp.asarray(NBR)[el]] == _i["plate"]
    ram = piston & ~bellows & ~wet & (ahead & (DAX == esax[:, None])).any(-1)                 # its rod bears on a plate
    below = pt1[jnp.asarray(NBR)[el, 3]]
    target = pt1[jnp.where(esax == 1, jnp.asarray(NBR)[el, 3], jnp.asarray(NBR)[el, orient[el]])]
    hammer = is_("hammer")
    n_ham = jnp.maximum(S @ hammer.astype(jnp.float32), 1.)
    blow_m = m_e + (C @ (mass_b * (part == _i["weight"]))) / n_ham
    n_spring = (C @ (part == _i["spring"]).astype(jnp.float32)) / n_ham
    tall = esax == 1
    lift_h = jnp.where(hammer & tall, blow_m * grav * STROKE / (2 * np.pi), 0.)
    swing = jnp.where(hammer, blow_m * (STROKE / 2) ** 2 / (4 * np.pi), 0.)
    w_drop = jnp.where(tall, 2 * np.pi * .35 * jnp.sqrt(grav / STROKE), 12.) * jnp.sqrt(1 + 1.5 * jnp.minimum(n_spring, 3))

    slide_e = slides[el] & ~turns[el]
    blade, stone, screw, drum, ground_wheel = (is_(n) for n in ("blade", "stone", "screw", "drum", "wheel"))
    above = jnp.asarray(NBR)[el, 2]
    heap = _pad(mass_b)[above] * (pt1[above] == _i["weight"])
    grind = jnp.minimum(.0125 * (m_e + heap) * grav, 200.)
    upright = eax == 1
    a3 = part.reshape(K.DESIGN_SHAPE)
    riser = (a3 == _i["screw"]) | (a3 == _i["pipe"])
    riser = (jnp.cumsum(~riser, 1) == 0).reshape(-1)[el]              # unbroken screw or pipe down to the water
    screw = screw & ~expander
    raises = screw & upright & riser
    squeezes = screw & upright & ~riser & (below == _i["plate"])
    conveys = screw & ~upright
    n_wheels = jnp.maximum(ground_wheel.sum(), 1)
    rolling = jnp.minimum(25., .35 * (mass_b * full).sum() * grav * Q.R_WHEEL / n_wheels)
    rim_e = on_rim[el]
    head = Q.PLUNGER * 1000 * grav / (2 * np.pi) * top
    sel = lambda d: sum(jnp.where(c, v, 0.) for c, v in d)
    tc = sel([(blade & slide_e, 12.), (blade & ~slide_e, jnp.where(rim_e, 30., 15.)), (stone, grind),
              (raises, .015 * 1000 * grav / (2 * np.pi)), (squeezes, 50.), (conveys, 15.), (drum, 25.),
              (ground_wheel, rolling), (wet, head), (ram, 15.)])
    tc = tc * jnp.where((raises | wet)[None], liquid[:, None], 1.)    # [p, e]
    w0 = sel([(blade & slide_e, 8.), (blade & ~slide_e, jnp.where(rim_e, 10., 20.)), (stone, 8.), (raises, 6.),
              (squeezes, 1.5), (conveys, 6.), (drum, 2.5), (ground_wheel, 3.), (wet, 5.), (ram, 4.)]) + 1e-3 + (~on)
    puff_q = Q.CYLINDER * puff / (2 * np.pi)
    q = swing + jnp.where(bellows, Q.CYLINDER / (2 * np.pi) * (puff_q / _BED) ** 2, 0.)
    c0 = lift_h + jnp.where(piston, 1.0, 0.)                          # packing rubs

    hands = is_("handle")
    seats = jnp.maximum(hands.sum() / 8., 1.)
    idle = S @ ((tc.max(0) > 0) | hammer | bellows | fan.any(-1)).astype(jnp.float32) <= 0
    hands = hands & ~idle                                             # nobody stands turning a wheel that turns nothing
    hand = 30. * hands / seats
    alive = on & ~jam

    # A cylinder that draws flame in through a valve: the gas cools, shrinks, and the air outside pushes the piston home.
    sips = (feeds[:, :, None] & (vfrom[:, None] == jnp.where(gon, gb, -4)) & von[:, None]).any(1)                # [e, g]
    sips = sips & (piston & ~steam & ~bellows & ~wet)[:, None]
    shut = jnp.where((drains & vair_out).any(-1), 1., .4)             # without a way out half the old gas stays

    def flame_pull(t, kg):
        """(N m at rest on each cylinder's train, m3/s of hot gas to be had), from fires at t [p, g] drawing kg/s of air."""
        drop = jnp.where(burns, jnp.maximum(t - 150, 0.) / (t + 273), 0.)
        return .12 * press0 * sweep * shut * (drop[:, None] * sips).max(-1), 1.25 * kg / air * (t + 273) / 288

    def torques(w, heat, hold_on):
        """w [p, e]: speed of each part's train. heat: (steam made kg/s, pull of cooling flame N m), both [p, e].
        -> pushes and loads as torque at the part, and steam pressure."""
        m_steam, (suck, gas) = heat
        we = w * ag
        # all cylinders on one fire share its gas: past that they draw cold air
        drawn = (we * sweep) @ sips.astype(jnp.float32)                  # [p, g]
        suck = suck * (jnp.minimum(1, gas / (drawn + 1e-9))[:, None] * sips).max(-1)
        th = hand * jnp.maximum(0., 1 - we / 10)
        rel = vdir - we * arm
        tp = push * rel * jnp.abs(rel)
        vol_s = (we * sweep * steam) @ same
        p = jnp.maximum(m_steam - _CONDENSE * _STEAM * press0 * vol_s, 0.) / (_CONDENSE * _STEAM * vol_s + leak + 1e-12)
        p = jnp.minimum(p, 5e6) * steam
        ts = (p * sweep * grip + suck / (1 + we / 4)) * hold_on       # flame needs time to cool
        x = we / w0
        tl = tc * (1 + _FILL) * x / (_FILL + x) + c0 + q * we ** 2
        return th, tp, ts, tl, p

    drag_all = drag + 1e-3
    mass_sum = lambda t: (t * ag) @ S

    def settle(w_lo, w_hi, heat, hold_on, n):
        """Bisect on log speed: pushes fall and loads rise with speed, so there is one balance."""
        def halve(_, bounds):
            lo, hi = bounds
            mid = .5 * (lo + hi)
            th, tp, ts, tl, _ = torques(jnp.exp2(mid), heat, hold_on)
            go = mass_sum((th + tp + ts) * mesh - tl) > drag_all
            return jnp.where(go, mid, lo), jnp.where(go, hi, mid)
        lo, hi = jax.lax.fori_loop(0, n, halve, (w_lo, w_hi))
        return .5 * (lo + hi)

    # --- fire: heat made = heat in the smoke + through walls + glowing faces + into boilers and pots
    ta = warmth                                                       # [p, 1]
    gwind = jnp.where(jnp.asarray(_Y)[gb] >= 2, _lanes(part)[gb], 0.) * wind                  # [p, g]
    fanned = fan.astype(jnp.float32)
    given = (share * puff_q[:, None])

    def fire(w, p):
        we = w * ag
        u = jnp.maximum(we * arm * paddle - jnp.maximum(vdir, 0), 0.)
        blown = _FAN * (gwind + u @ fanned) + (we * bellows) @ given
        blown = blown / (1 + blown / _AIRMAX)
        kg = (_AIR0 * draw + blown) * air * burns                            # kg/s of air
        heat = 3.0e6 * kg
        tsat = 100 * jnp.maximum((p + press0) / 1e5, .1) ** .25       # C, boiling point
        smoke = 1120 * (kg * (excess - .25 * blown / (blown + .02)) + 1.5 * heat / (energy * 1e6 + 1e5)) + 1e-3
        hb = u_boil.sum(-1) * burns
        tb = jnp.maximum(jnp.where(H > 0, tsat[:, :, None], 0.).max(1), 100 * (press0 / 1e5) ** .25)
        lin = 1.05 * smoke + u_wall + u_lost + u_pot + .35 * u_charge
        const = heat + lin * ta + hb * tb
        k4 = 5.1e-8 * area
        t0 = (ta + 273.) ** 4
        t = const / (lin + hb)
        for _ in range(5):                                            # Newton from above on a convex curve
            tk = t + 273.
            f = (lin + hb) * t + k4 * (tk ** 4 - t0) - const
            t = t - f / (lin + hb + 4 * k4 * tk ** 3)
        t = jnp.maximum(t, ta)
        boil = (jnp.maximum(t[:, None] - tsat[:, :, None], 0.) * H).sum(-1) / _LATENT        # kg/s for each piston's room
        return t, boil, heat, k4 * ((t + 273.) ** 4 - t0), blown, smoke

    w = jnp.full((K.N_PROBES, N_ACT), -20.)
    p = jnp.zeros((K.N_PROBES, N_ACT))
    zero = jnp.zeros((K.N_PROBES, N_ACT))
    hold_on = zero + 1.
    t_fire, boil, made, *_ = fire(zero, p)
    w = settle(zero - 8., zero + 9., (boil, flame_pull(t_fire, made / 3e6)), hold_on, 13)
    for n in (9, 9):
        rate = jnp.exp2(w)
        p = torques(rate, (boil, (0., jnp.zeros_like(t_fire))), hold_on)[4]
        # a crank pushed only half the time needs turning mass to carry it past the dead points
        spin = inertia * rate ** 2
        carry = spin / (spin + .15 * p * Q.CYLINDER + 1e-3)
        hold_on = jnp.where(has_crank, .3 + .7 * carry, 1.)
        t_fire, new, made, *_ = fire(rate, p)
        boil = jnp.sqrt(boil * new)                                   # damped: steam and speed chase each other
        warm_gas = (boil, flame_pull(t_fire, made / 3e6))
        w = settle(jnp.maximum(w - 1.5, -8.), jnp.minimum(w + 1.5, 9.), warm_gas, hold_on, n)
    speed = jnp.where((w > -7.) & alive, jnp.exp2(w), 0.)
    th, tp, ts, tl, p = torques(speed, warm_gas, hold_on)
    t_fire, _, heat, glow, blown, smoke = fire(speed, p)

    # --- power through each train; loads can never take more than arrives after losses
    we = speed * ag
    into = (th + tp + ts) * we
    p_in = into @ S * mesh
    p_load = (tl * we) @ S
    fed = jnp.clip((p_in - drag_all * speed) / jnp.maximum(p_load, 1e-6), 0., 1.)
    got = tl * we * fed * alive                                       # W taken by each acting part
    source_w = jnp.maximum(into, 0.) * alive

    # --- strength
    strain = ((jnp.abs(th + tp) + ts) * ag) @ S * weak * alive        # [p, e] 1 = breaks
    bulge = jnp.where(steam, p / pmax, 0.)
    gmat = jnp.minimum(gprop[..., PR["melt"]], jnp.where(lump > 0, 9999., gprop[..., PR["ignite"]]))
    rise = t_fire - ta
    up = jnp.arange(6) == 2
    flue = up & (gp == _i["pipe"])
    wetted = .3 + .3 * (1 - gcon) ** 4                                # water cools a wall only as far as heat gets through it
    cooled = jnp.asarray(Q.BLAST)[gp] & ~flue                         # by the air it blows
    lap = jnp.select([gves & ~boiler, boiler, flue, gpla, cooled], [.92, wetted, .3, .5 + .1 * up, .12], .28 + .12 * up) * (gp > 0)
    scorch = ((ta[..., None] + rise[..., None] * lap) / jnp.maximum(gmat, 1.) * (burns[:, None] & (gp > 0))).max((1, 2))
    glim = jnp.minimum(prop[gb, PR["melt"]], prop[gb, PR["ignite"]])
    scorch = jnp.maximum(scorch, ((ta + .72 * rise) / jnp.maximum(glim, 1.) * burns).max(1))
    stands = (strain.max(-1) < 1) & (bulge.max(-1) < 1.1) & (scorch < 1) & (squash < 1) & ~unmade      # [p]
    live = stands.astype(jnp.float32)

    # --- what reaches the work
    x = we / w0
    best = lambda z: (2 * z / (1 + z * z)) ** .7
    quality = best(x)
    blow = blow_m * grav * STROKE * tall + .5 * blow_m * (we * STROKE / 2) ** 2
    knock = blow / (blow + 40.) / (1 + (we / w_drop) ** 4)
    edge = h_e / (h_e + 2.)
    flat, plated = eax == 1, target == _i["plate"]
    useful = jnp.stack([
        got * (hammer & ~plated) * knock * edge * .85 + got * stone * quality * edge * jnp.where(flat, .8, .4),   # crush
        got * blade * quality * h_e / (h_e + 3.) * .9,                                       # cut
        (got * raises * .8 + got * wet * hold_w * tc / jnp.maximum(tc + c0, 1e-6) * .9) * quality * liquid[:, None],                     # lift
        0 * got, 0 * got,
        got * (drum + ground_wheel) * quality * .85 + got * conveys * quality * .6,          # haul
        got * (hammer & plated) * knock * .85 + got * squeezes * quality * .8 + got * ram * quality * tc / jnp.maximum(tc + c0, 1e-6) * .8,               # press
        got * stone * best(we / 25.) * jnp.where(flat, .15, .45)], -1)                       # spin
    useful = useful.at[..., FX["spin"]].min(got * .95 - useful[..., FX["crush"]])
    work = useful.sum(1)                                              # [p, effect] W
    seep = .5 * u_boil * pulse * jnp.maximum(t_fire[..., None] - 100, 0.) * burns[:, None]    # W into rooms that pump
    lifted = (.006 * seep * r_keep * r_top / (r_top + 1)).sum((1, 2)) * liquid                # W of water raised
    work = work.at[:, FX["lift"]].add(lifted)
    warm = (.5 * glow + .85 * (u_wall + u_pot) * rise + .5 * u_boil.sum(-1) * jnp.maximum(t_fire - 100, 0) * .6
            ).clip(0) * burns
    charge_dt = .92 * rise
    q_pot = .35 * u_charge * rise * burns                             # into charges standing in pots
    q_bed = .05 * smoke * rise * burns                                # into lumps in the fire: more draught, more charge
    # only charges about as hot as the hottest count towards the temperature the profile reports
    near = jnp.clip(1.2 - (jnp.where(burns, charge_dt, 0.).max(-1, keepdims=True) - charge_dt) / 150., 0., 1.)
    by_hand, by_rest = (th * we * alive).sum(-1), ((jnp.maximum(tp, 0) + jnp.maximum(ts, 0)) * we * alive).sum(-1) + lifted
    hours = WEEK - (WEEK - WORK_S) * by_hand / jnp.maximum(by_hand + by_rest, 1e-3)           # s of running in a week
    smelt = (near * (q_pot + q_bed) / (1000. * charge_dt + 2e5)).sum(-1) * hours / 1000
    eff = work * hours[:, None] / 1000 / PER_KG
    eff = eff.at[:, FX["lift"]].set(work[:, FX["lift"]] * hours / (1000 * grav) / 1000)
    eff = eff.at[:, FX["haul"]].set(work[:, FX["haul"]] / 1000)
    eff = eff.at[:, FX["warm"]].set(warm.sum(-1) / 1000 * hours / WEEK).at[:, FX["smelt"]].set(smelt)
    eff = jnp.nan_to_num(eff.clip(0)) * live[:, None]
    hottest = jnp.where(burns, ta + charge_dt, ta).max(-1)
    temp = jnp.where(stands, hottest, warmth[:, 0])
    fuel = (heat / (jnp.maximum(energy, .5) * 1e6)).sum(-1) * hours * live

    # --- wear: strain, hot metal, brittle parts being knocked, soft edges doing hard work
    worst = lambda z: (z * live).max()
    shaken = ((we > 0) & hammer).any(0)
    shock = jnp.where(shaken, (C * (1 - tough)).max(-1), 0.).max()
    grindoff = ((useful.sum(-1) * live[:, None]).max(0) / 1000 / (h_e + .5)).sum()
    wear = 1 / 1500 + .05 * worst(strain.max(-1)) ** 3 + .04 * worst(scorch) ** 8 + .004 * shock + .01 * grindoff
    pot_heat = jnp.where((gves & ~boiler)[None], (1 - gprop[..., PR["toughness"]]) * (rise[..., None] / 1500) ** 2, 0.)
    cracks = .03 * worst((pot_heat * burns[:, None]).max((1, 2)))
    kettle = jnp.where(in_sup | in_room, 1 - tough, 0.).max(-1) ** 2                          # brittle walls tire under steam
    cracks = cracks + .06 * worst((jnp.where(steam, p / (p + .3 * press0), 0.) * kettle).max(-1))
    burst = jnp.clip(jax.nn.sigmoid(14 * (worst(bulge.max(-1)) - .9)) * (worst(bulge.max(-1)) > 0) + cracks, 0, 1)
    life = jnp.clip(1 / (wear + .3 * burst), 1., 5000.)
    crew = jnp.minimum(8., hands.sum() + .25 * burns.sum() + .25 * jnp.minimum((got.max(0) > 1).sum(), 4))
    mass = ((mat[:, None] == jnp.arange(K.N_MATS)) * mass_b[:, None]).sum(0)
    power = source_w.sum(-1) * live
    # animation speeds in the probe where it turns hardest
    pick = jnp.argmax(power + (eff / UNIT).sum(-1) * 1e-3)
    shown = jnp.where(C.any(0), (speed * way)[pick][jnp.argmax(C, 0)] * gear, 0.)
    ok = (eff / UNIT > 1).any() & ~loose & (life >= 2) & (burst < .6)
    prof = Profile(effect=eff, temp=temp, fuel=fuel, crew=crew, mass=mass, life=life, burst=burst, power=power,
                   omega=jnp.nan_to_num(shown).reshape(K.DESIGN_SHAPE), ok=ok)
    info = dict(work=work * live[:, None], hands_w=(th * we * alive).sum(-1), flow_w=(jnp.maximum(tp, 0) * we * alive).sum(-1),
                steam_w=(ts * we * alive).sum(-1), heat_w=heat.sum(-1), pressure=p, t_fire=t_fire, blown=blown, strain=strain,
                bulge=bulge, pulse_w=seep.sum((1, 2)), scorch=scorch, squash=squash, speed=we, block=el, on=on, stands=stands, loose=loose,
                steam=steam, bellows=bellows, wet=wet, hours=hours, train=mlab, gear=gear, got=got, jam=jam, fed=fed, useful=useful, p_in=p_in * alive, p_load=p_load * alive,
                p_drag=drag_all * speed, charge_w=(q_pot + q_bed).sum(-1), warm_w=warm.sum(-1), boil_w=boil * _LATENT, same=same,
                turns=turns, tax=tax, slides=slides, sax=sax)
    # a machine that breaks in some weather gives nothing and is given nothing there
    for k in ("hands_w", "flow_w", "steam_w", "heat_w", "pulse_w", "charge_w", "warm_w"):
        info[k] = info[k] * live
    return prof, info


STROKE_ARM = Q.STROKE / np.pi      # sliding friction as an arm: two strokes per turn
STROKE = Q.STROKE


def evaluate(design: Design, mats: Mats, causes: Causes) -> Profile:
    """Test one machine under all of names.PROBES. vmap over design for many."""
    return measure(design, mats, causes)[0]
