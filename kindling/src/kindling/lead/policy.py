"""How a leader decides what the hands should do.

plan = softmax(net(state of the settlement, temper) + bodily need + the leader's own nature + creed + this season's hunch)

- `net` is one small network shared by everyone: common sense, learned.
- nature is a fixed push from temperament that learning cannot remove, so quirks always have consequences.
- creed is a personal habit; it moves toward hunches that paid off and toward the creed of better-off neighbours.
- the hunch is a fresh random lean each season. How the settlement then fares, compared with what a critic expected
  from its circumstances, is the learning signal for net and creed (policy gradient over seasons).
"""
import pathlib
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K
from ..core.det import segsum
from ..core.names import P, PL, T
from .tree import unit

FEATURES = ["bias", "fed", "warm", "food_weeks", "fuel", "goods", "housed", "temp", "outlook", "worst", "game", "land",
            "crop", "forest", "ore", "wet_power", "threat", "sick", "uv", "crowd", "machines",
            *[f"want_{i}" for i in range(K.N_EFFECTS)]]
F = len(FEATURES)
FI = {n: i for i, n in enumerate(FEATURES)}
HID = 16
BINS = 16                 # a settlement remembers how warm each sixteenth of the climate year was
FORESIGHT = 0.85          # weight of next season's worth against this one's
HUNCH = 0.15              # size of the seasonal lean, in logits (training uses more; the value lives in learn.lead)

CALL = 3.3                # logits a call to arms adds to raiding while it lasts

FIXED = jnp.array([.50, .15, .08, .07, .06, .05, .05, .04], jnp.float32)   # the baseline split, in PLAN order


def _nature():
    m = np.zeros((K.N_TEMPER, K.N_PLAN), np.float32)
    for t, p, v in [("curious", "invent", .9), ("curious", "food", -.1), ("bold", "raid", .7), ("bold", "trade", .25),
                    ("bold", "food", -.15), ("greedy", "mine", .4), ("greedy", "trade", .5), ("greedy", "raid", .4),
                    ("greedy", "food", -.2), ("patient", "build", .5), ("patient", "fuel", .25), ("patient", "raid", -.3),
                    ("harsh", "raid", .5), ("harsh", "make", .3), ("harsh", "invent", -.3), ("wander", "trade", .5),
                    ("wander", "build", -.35), ("teach", "invent", .4), ("teach", "make", .2), ("loyal", "raid", .15)]:
        m[T[t], PL[p]] = v
    return m


NATURE = 1.5 * _nature()


def fresh_net(key):
    k = jax.random.split(key, 2)
    return {"wx": .3 * jax.random.normal(k[0], (F, HID)) / F ** .5, "wt": .3 * jax.random.normal(k[1], (K.N_TEMPER, HID)) / 8 ** .5,
            "out": jnp.zeros((HID, K.N_PLAN)), "skip": jnp.zeros((F, K.N_PLAN)).at[0].set(jnp.log(FIXED)),
            "val": jnp.zeros(F)}


def drive(x):
    """[n, N_PLAN] what bellies, rooms and stores demand of anyone, learned or not. Want pulls hands to food and
    fuel; full stores with no winter coming set them free for tools, digging and new ideas, most of all where
    much is wanted. The toy economy prices invention poorly, so this part is not left to training there."""
    f = lambda n: x[:, FI[n]]
    c = lambda v: jnp.clip(v, 0, 1)
    bare = c(1 - f("food_weeks") / .33)                                # under four weeks in store
    chill = c(1 - f("fuel") / .1) * c(.6 - f("temp"))
    plenty = c((f("food_weeks") - .33) / .3) * f("fed") * c(2 * f("warm") - 1) * (1 - .7 * c(-f("outlook")))   # 4..14 weeks
    lack = x[:, FI["want_0"]:].max(1)                                  # the machine effect most missed here
    d = jnp.zeros((x.shape[0], K.N_PLAN))
    put = {"food": 2.2 * c(1 - f("fed")) + .7 * bare - 1.4 * plenty,
           "fuel": 1.8 * c(1 - f("warm")) + .7 * chill - .8 * c((f("fuel") - .3) / .3),
           "build": 2.2 * c(1 - f("housed")), "mine": .6 * plenty, "make": .7 * plenty + 1.6 * f("machines"),
           "invent": .7 * plenty + 1.8 * lack * (.35 + .65 * plenty), "trade": .4 * plenty}
    return d.at[:, jnp.array([PL[k] for k in put])].set(jnp.stack(list(put.values()), 1))


def trade_pay(w):
    """[S] what a porter could earn on the best errand to a neighbour, in weeks of ordinary work per week on the road.
    Leaders know their neighbours' wants from talk; the toy economy had next to no trade to learn this from."""
    s = w.sites
    t = jnp.clip(s.link, 0)
    v, vt = s.value[:, None], s.value[t]
    has = lambda x: x > .05                                        # a load to spare
    gain = jnp.maximum((vt - v) * has(s.stock)[:, None], (v - vt) * has(s.stock)[t]).max(-1)
    return jnp.where((s.link >= 0) & s.alive[t], .05 * gain / (2 * s.cost + .03), 0.).max(1)


def load_net(key):
    """Founders start with instincts trained in the toy economy (tools/leader_experiment.py --train)."""
    f = pathlib.Path(__file__).with_name("instincts.npz")
    net = fresh_net(key)
    if f.exists():
        z = np.load(f)
        if all(k in z and z[k].shape == v.shape for k, v in net.items()):
            return {k: jnp.asarray(z[k], jnp.float32) for k in net}
    return net


def logits(net, x, temper, at=None):
    """x: [n, F] settlement features. With `at` ([Q] site row) temper is per person and x is gathered cheaply."""
    h, s = x @ net["wx"], x @ net["skip"]
    if at is not None:
        h, s = h[at], s[at]
    return s + jnp.tanh(h + temper @ net["wt"]) @ net["out"]


def food_weeks(w):
    pw = (w.sites.stock * w.mats.props[:, P["food"]] * 1000).sum(1)
    return pw / jnp.maximum(w.sites.pop, 1)


def features(w, cfg, mem):
    """What a settlement knows about itself, all roughly in -1..1."""
    s, c = w.sites, jnp.clip(w.sites.cell, 0)
    heads = jnp.maximum(s.pop, 1).astype(jnp.float32)
    props = w.mats.props
    sat = lambda v, half: v / (jnp.abs(v) + half)
    per = lambda v, half: sat(jnp.maximum(v, 0) / heads, half)
    temp = w.sky.temp[c]
    phase = _phase(w)
    cal = mem["calendar"]
    ahead = cal[:, (phase + jnp.arange(1, 5)) % BINS].mean(1)        # the coming quarter of the climate year
    x = [jnp.ones(cfg.max_sites), s.fed, s.warm, sat(food_weeks(w), 8.),
         per((s.stock * props[:, P["energy"]] * (props[:, P["food"]] < .02)).sum(1) * 1000, 3000.),
         per((s.stock * (props[:, P["hardness"]] > 3) * (props[:, P["food"]] <= 0)).sum(1), .1),
         jnp.clip(s.house / heads, 0, 1.5), temp / 30, (ahead - temp) / 20, (cal.min(1) - temp) / 30,
         w.life.game[c], w.land.soil[c] * w.water.moist[c] * jnp.clip((temp + 5) / 20, 0, 1), w.life.crop[c],
         w.life.forest[c], sat(w.land.ore[c].sum(1), 10.), sat(w.water.speed[c], 1.), mem["threat"], w.life.plague,
         w.sky.uv[c], jnp.log2(heads) / 10, sat((s.count * (s.machine >= 0)).sum(1) / heads, .1)]
    x = jnp.concatenate([jnp.stack(x, 1), s.want], 1)
    return jnp.where(s.alive[:, None], jnp.clip(jnp.nan_to_num(x), -3, 3), 0.)


def _phase(w):
    year = jnp.maximum(K.STEPS_PER_YEAR * w.causes.year_scale, 1.)
    return jnp.floor(jnp.mod(w.step / year, 1.) * BINS).astype(jnp.int32) % BINS


def remember_weather(w, mem):
    t = jnp.nan_to_num(w.sky.temp[jnp.clip(w.sites.cell, 0)])
    ph = _phase(w)
    cal = mem["calendar"]
    return cal.at[:, ph].set(cal[:, ph] + .3 * (t - cal[:, ph]))


def hunch(uid, step, seed):
    """A person's private lean this season; needs no storage."""
    season = step // K.STEPS_PER_SEASON
    u = jnp.stack([unit(uid, season, seed + 101 + k) for k in range(2 * K.N_PLAN)], 1)
    a, b = u[:, :K.N_PLAN], u[:, K.N_PLAN:]
    return jnp.sqrt(-2 * jnp.log(1 - a)) * jnp.cos(2 * jnp.pi * b)


def plans(w, mem, x, seed):
    """[Q, N_PLAN] what each person would order, and their hunch."""
    p = w.ppl
    z = hunch(p.uid, w.step, seed)
    at = jnp.clip(p.site, 0)
    push = drive(x).at[:, PL["raid"]].add(CALL * jnp.clip(mem["call"] / 4, 0, 1))
    push = push.at[:, PL["trade"]].add(1.5 * jnp.clip(jnp.log(trade_pay(w) + 1e-6), 0, 2))
    m = logits(mem["net"], x, p.temper, at) + push[at] + p.temper @ NATURE + mem["creed"] + mem["hunch"] * z * mem["learning"]
    plan = jax.nn.softmax(jnp.clip(m, -8, 8), -1)
    return jnp.where(mem["fixed"] > 0, FIXED, plan), z


def wealth(w):
    """How well set up a settlement is for the future, 0..~3."""
    s = w.sites
    heads = jnp.maximum(s.pop, 1)
    fw = food_weeks(w)
    n = (s.count * (s.machine >= 0)).sum(1) / heads
    return fw / (fw + 10) + .5 * jnp.clip(s.house / heads, 0, 1) + n / (n + .1)


def learn(w, mem, x1, seen, zbar, temper):
    """End of a season: score every settlement against the critic, move critic and shared net, return the advantage.

    Sowing pays two seasons later, so the score is this season's life plus what the critic thinks the present state
    is worth from here on, minus what it thought a season ago (one-step actor-critic with seasons as steps).
    seen and temper belong to whoever gave the orders here, who may live elsewhere and judge by their own home.
    """
    s = w.sites
    n = jnp.maximum(mem["weeks"], 1.)
    grow = jnp.log(jnp.maximum(s.pop, 1) / jnp.maximum(mem["pop0"], 1.))
    reward = mem["sum_r"] / n - .8 + 3 * jnp.clip(grow, -.5, .5) + .3 * jnp.clip(wealth(w) - mem["wealth0"], -1, 1)
    ok = (s.alive & (s.pop > 0) & (mem["pop0"] > 0) & (mem["weeks"] >= K.STEPS_PER_SEASON - 1)).astype(jnp.float32)
    size = ok * jnp.sqrt(jnp.minimum(s.pop, 400) / 20.)
    tot = jnp.maximum(size.sum(), 1.)
    net = mem["net"]
    target = jnp.clip(reward + FORESIGHT * (x1 @ net["val"]), -6, 6)
    adv = target - mem["x0"] @ net["val"]
    mean = (size * adv).sum() / tot
    var = mem["var"] + jnp.where(ok.sum() > 0, .1, 0.) * ((size * (adv - mean) ** 2).sum() / tot - mem["var"])
    a = jnp.clip((adv - mean) / jnp.sqrt(var + 1e-4), -2.5, 2.5) * ok

    def loss(net):
        mu = logits(net, seen, temper)
        pg = -(size * a * (mu * zbar).sum(1)).sum() / tot / mem["hunch"]
        # Weak pull toward an even split: a job nobody does can never be found useful again.
        even = (size[:, None] * jax.nn.log_softmax(mu)).sum() / tot
        return pg - .003 * even + .5 * (size * (target - mem["x0"] @ net["val"]) ** 2).sum() / tot

    g = jax.grad(loss)(net)
    k = mem["gen"] + 1
    m = jax.tree.map(lambda m, g: .9 * m + .1 * g, mem["m"], g)
    v = jax.tree.map(lambda v, g: .99 * v + .01 * g * g, mem["v"], g)
    lr = mem["rate"] * mem["learning"] * (ok.sum() > 0)
    net = jax.tree.map(lambda t, m, v: t - lr * (m / (1 - .9 ** k)) / (jnp.sqrt(v / (1 - .99 ** k)) + 1e-3), net, m, v)
    return {**mem, "net": net, "m": m, "v": v, "var": var, "gen": k}, a


def site_mean(x, site, where, n):
    """Mean of [Q, k] by site."""
    c = segsum(where.astype(jnp.float32), site, n)
    return segsum(jnp.where(where[:, None], x, 0.), jnp.where(where, site, -1), n) / jnp.maximum(c, 1.)[:, None]
