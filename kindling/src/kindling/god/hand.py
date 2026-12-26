"""The world opened up on the host, with the helpers every action shares.

Actions are rare, irregular and take arguments of every shape, so they run in numpy rather than under jit: nothing is
compiled while someone waits for their meteor, and the result cannot depend on the device. Everything random comes from
(planet key, step, action, how many are alive, events already told this week), so a logged action replays exactly
while the same deed done twice in a week rolls new dice.
"""
import functools
import zlib
import jax
import jax.numpy as jnp
import numpy as np
from ..core import config as K, events
from ..core.names import EV
from .spec import BadAction

SITE_REACH = 12.         # km: closer than this counts as "at" a settlement
CARRY_T = .06            # tonnes a walker brings, as in people.journeys
HEIGHT = (-11000., 12000.)


class Hand:
    """h["land.height"] is a writable numpy copy of that field; h.world() puts back whatever was opened."""

    def __init__(self, w, cfg, g, action):
        self.w, self.cfg, self.g, self.act = w, cfg, g, action
        self.open, self.told = {}, []
        self.step = int(w.step)
        self.area = np.asarray(g.area, np.float64)
        self.nbr = np.asarray(g.nbr)
        self.xyz = np.asarray(g.xyz, np.float64)
        self.size_km = float(np.sqrt(self.area.mean()))
        raw = w.key if not jnp.issubdtype(w.key.dtype, jax.dtypes.prng_key) else jax.random.key_data(w.key)
        name = zlib.crc32(repr(sorted((k, v) for k, v in action.items() if k != "design")).encode())
        seed = [int(x) for x in np.asarray(raw).ravel()] + [self.step, name, int(np.asarray(w.ppl.alive).sum()), int(w.ev.n)]
        self.rng = np.random.Generator(np.random.Philox(np.random.SeedSequence(seed)))

    # --- fields ---------------------------------------------------------------------------------------------------------
    def _leaf(self, path):
        return functools.reduce(getattr, path.split("."), self.w)

    def __getitem__(self, path):
        if path not in self.open:
            self.open[path] = np.array(self._leaf(path))
        return self.open[path]

    def __setitem__(self, path, x):
        old = self._leaf(path)
        self.open[path] = np.broadcast_to(np.asarray(x).astype(old.dtype), old.shape).copy()

    def world(self):
        """The world with every opened field put back."""
        tree = {}
        for path, x in self.open.items():
            assert not np.issubdtype(x.dtype, np.floating) or np.isfinite(x).all(), f"god: {path} is not finite"
            *up, last = path.split(".")
            tree.setdefault(".".join(up), {})[last] = jnp.array(x)      # a real copy: the recorder donates its buffers

        def put(node, at):
            kw = dict(tree.get(at, {}))
            head = f"{at}." if at else ""
            for sub in sorted({p[len(head):].split(".")[0] for p in tree if p and p.startswith(head)}):
                kw[sub] = put(getattr(node, sub), head + sub)
            return node.replace(**kw) if kw else node
        self.w, self.open = put(self.w, ""), {}
        return self.w

    def tell(self, kind, cell, mag, a=-1, b=-1):
        self.told.append((EV[kind], int(cell), int(a), int(b), float(np.clip(mag, 0, 1))))

    def finish(self):
        w = self.world()
        ev = w.ev
        # one step holds 16 events: the act itself comes first, a coast full of drowned villages last
        rank = lambda t: (t[0] != EV["god_act"], t[0] in (EV["site_founded"], EV["site_abandoned"]), -t[4])
        for kind, cell, a, b, mag in sorted(self.told, key=rank)[:K.EVENTS_PER_STEP]:
            ev = events.emit(ev, kind, cell, a, b, mag, True)
        return w.replace(ev=ev)

    # --- places ---------------------------------------------------------------------------------------------------------
    def km(self, cell):
        """[C] great-circle distance, exact also for near neighbours."""
        return self.km_to(cell, slice(None))

    def km_to(self, cell, cells):
        """km from `cell` to some cells."""
        d = np.linalg.norm(self.xyz[cells] - self.xyz[cell], axis=-1)
        return 2 * K.RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))

    def bump(self, cell, radius):
        """[C] 1 at `cell`, smooth, 0 beyond `radius` km. The cell itself always feels it, however coarse the grid."""
        return np.clip(1 - (self.km(cell) / max(radius, 1e-3)) ** 2, 0, 1) ** 2

    def land(self):
        return self["land.height"] > 0

    def dry(self):
        """Where a settlement can stand (as people.journeys.is_land)."""
        return self.land() & (self["water.lake"] < .5)

    def sites(self):
        """Rows of living settlements."""
        return np.flatnonzero(self["sites.alive"] & (self["sites.cell"] >= 0))

    def at_sites(self, x, fill=0.):
        """A cell field read at each settlement row."""
        out = np.full(self.cfg.max_sites, fill, np.float64)
        s = self.sites()
        out[s] = x[self["sites.cell"][s]]
        return out

    def nearest_site(self, cell, within=np.inf, but=()):
        """Row of the closest living settlement within that many km, or -1. Ties go to the lower row."""
        s = self.sites()
        if len(but):
            s = s[~np.isin(s, but)]
        if not len(s):
            return -1
        d = self.km_to(cell, self["sites.cell"][s])
        k = int(np.argmin(d))
        return int(s[k]) if d[k] <= within else -1

    def care(self, x):
        """Cell where field x matters to most people; its peak when nobody is there."""
        s = self.sites()
        if len(s):
            v = x[self["sites.cell"][s]] * self["sites.pop"][s]
            if v.max() > 0:
                return int(self["sites.cell"][s[np.argmax(v)]])
        return int(np.argmax(x))

    # --- people ---------------------------------------------------------------------------------------------------------
    def person(self, uid):
        hit = np.flatnonzero((self["ppl.uid"] == uid) & self["ppl.alive"])
        if not len(hit):
            raise BadAction(f"nobody alive has the number {uid}")
        return int(hit[0])

    def members(self, at_site):
        """[Q] a site field read by everyone alive, 0 for the rest."""
        s = self["ppl.site"]
        ok = self["ppl.alive"] & (s >= 0) & (s < self.cfg.max_sites)
        return np.where(ok, at_site[np.clip(s, 0, self.cfg.max_sites - 1)], 0.)

    def kill(self, who, cause):
        """End lives through `people`, which keeps leaders, heads and headcounts right."""
        who = who & self["ppl.alive"]
        if who.any():
            self.w = _kill()(self.world(), jnp.array(who), cause)
        return int(who.sum())

    def harm(self, at_site, death, cause):
        """Wreck settlements: at_site [S] 0..1 share of houses, stores and machines lost; death [S] 0..1 chance to die."""
        at_site, S = np.clip(at_site, 0, 1), self.cfg.max_sites
        if not (at_site > 0).any() and not (death > 0).any():
            return 0
        self["sites.house"] *= (1 - at_site).astype(np.float32)
        self["sites.stock"] *= (1 - .8 * at_site[:, None]).astype(np.float32)
        lose = np.floor(self["sites.count"] * at_site[:, None] + self.rng.random((S, K.MACHINE_SLOTS)))
        lose = np.where(at_site[:, None] > .02, lose, 0)
        self["sites.count"] = np.maximum(self["sites.count"] - lose, 0)
        gone = (self["sites.count"] <= 0) & (lose > 0)
        self["sites.machine"][gone] = -1
        self["sites.wear"][gone] = 0
        p = self.members(np.clip(death, 0, 1))
        died = self.kill(self.rng.random(self.cfg.max_people) < p, cause)
        hurt = 1 - .6 * self.members(np.maximum(at_site, death))
        self["ppl.health"] = np.where(self["ppl.alive"], self["ppl.health"] * hurt, self["ppl.health"])
        return died

    def count_people(self):
        s = self["ppl.site"][self["ppl.alive"]]
        S = self.cfg.max_sites
        self["sites.pop"] = np.bincount(s[(s >= 0) & (s < S)], minlength=S)
        h = self["sites.head"]
        r = np.clip(h, 0, None)
        away = (h >= 0) & (~self["ppl.alive"][r] | (self["ppl.site"][r] != np.arange(S)))
        self["sites.head"][away] = -1            # `lead` finds who has the most say now

    def settle(self, rows, cell, within=SITE_REACH, but=()):
        """Bring these people to the settlement at `cell`, or have them found one there, with what they can carry.
        Returns the settlement row, or -1 when there is neither a settlement nor a free row. Keeps `sites.pop` right;
        call count_people() when everyone has arrived, to clear heads who left. but: settlements that take nobody in."""
        rows = np.asarray(rows, int)
        S = self.cfg.max_sites
        to = self.nearest_site(cell, max(within, .8 * self.size_km), but=np.union1d(self["ppl.site"][rows], np.asarray(but, int)))
        new = to < 0
        if new:
            free = np.flatnonzero(~self["sites.alive"])
            if not len(free):
                return -1
            to = int(free[0])
        # everyone takes a fair share of what they had at home, as much as they can carry, food first
        stock, bag = self["sites.stock"], np.zeros(K.N_MATS)
        for s, n in zip(*np.unique(self["ppl.site"][rows], return_counts=True)):
            if not 0 <= s < S or s == to:
                continue
            fair, left = stock[s] * min(1., n / max(int(self["sites.pop"][s]), 1)), CARRY_T * n
            self["sites.pop"][s] -= n
            for m in (K.MEAT, K.GRAIN, *[m for m in range(K.N_MATS) if m not in (K.MEAT, K.GRAIN)]):
                x = min(float(fair[m]), left)
                bag[m] += x
                stock[s, m] -= x
                left -= x
        if new:
            self._found(to, cell, len(rows), bag)
        else:
            self["sites.pop"][to] += len(rows)
            stock[to] += bag.astype(np.float32)
        np.maximum(stock, 0, out=stock)
        self["ppl.site"][rows] = to
        return to

    def _found(self, r, cell, n, bag):
        """A fresh settlement row; the same start `people` gives a band."""
        zero = ("labour", "wear", "count", "output", "want", "value", "cost", "traded")
        for k, v in dict(alive=True, cell=cell, uid=int(self["next_site_uid"]), founded=self.step, pop=n, head=-1, stock=bag,
                         house=.4 * n, warm=.75, fed=.9, machine=-1, link=-1, path=-1, **{z: 0 for z in zero}).items():
            self[f"sites.{k}"][r] = v
        self["life.plague"][r] = 0
        self["next_site_uid"] = self["next_site_uid"] + 1
        try:
            from ..people import graves as G
        except ImportError:                     # FALLBACK: without `people` nobody keeps notes on settlements
            G = None
        if G and self.cfg.max_people > self.cfg.max_sites + 1:
            note = np.array(G.FRESH)
            note[G.LEFT] = self.step
            self["ppl.skill"][self.cfg.max_people - self.cfg.max_sites + r] = note
        self.tell("site_founded", cell, n / 60, a=self["sites.uid"][r])

    def end_site(self, r, pop):
        """pop: how many lived there before it ended."""
        self.tell("site_abandoned", self["sites.cell"][r], pop / (pop + 60), a=self["sites.uid"][r])
        self["sites.alive"][r] = False
        self["sites.machine"][r], self["sites.count"][r], self["sites.stock"][r] = -1, 0, 0


@functools.lru_cache(maxsize=1)
def _kill():
    try:
        from ..people import kill
        return jax.jit(kill, static_argnums=2)
    except ImportError:                         # FALLBACK until `people` is there: clear the row and the headcount
        from ..core.det import segcount

        def plain(w, died, cause):
            p, S = w.ppl, w.sites.alive.shape[0]
            alive = p.alive & ~died
            boss = jnp.where((p.leader >= 0) & died[jnp.clip(p.leader, 0)], -1, p.leader)
            head = jnp.where((w.sites.head >= 0) & died[jnp.clip(w.sites.head, 0)], -1, w.sites.head)
            return w.replace(ppl=p.replace(alive=alive, leader=boss), sites=w.sites.replace(pop=segcount(p.site, S, alive), head=head))
        return plain
