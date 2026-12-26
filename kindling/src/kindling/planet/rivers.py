"""Where water goes: lift every hollow to its rim, then each cell drains to its steepest lower neighbour."""
import jax
import jax.numpy as jnp
from ..core.det import segsum

HIGH = 1e9
BASIN_KM2 = 2500.0    # least catchment that can keep a salt lake from overflowing


def _bound(h, base, down, tilt):
    """A surface nowhere below the answer: the level water needs to leave by the old rivers."""
    if down is None:
        return jnp.where(base, h, HIGH)
    n = h.shape[0]
    me = jnp.arange(n, dtype=jnp.int32)
    ptr = jnp.where(base, me, down)
    need, rise = h, jnp.where(base, 0.0, tilt)
    for _ in range(int(n - 1).bit_length()):
        need, rise, ptr = jnp.maximum(need, rise + need[ptr]), rise + rise[ptr], ptr[ptr]
    return jnp.where(base, h, jnp.where(base[ptr], need, HIGH))


def fill(h, base, g, tilt, down=None):
    """Lowest surface >= h that falls by at least `tilt` metres on every step toward a `base` cell.
    Because the fall is strict, following it can never loop. `down` from an earlier, similar ground is only a head
    start (it changes the time taken, not the answer)."""
    cap = 8 * int(h.shape[-1] ** 0.5) + 64

    def cond(s):
        return s[1] & (s[2] < cap)

    def body(s):
        w = s[0]
        for _ in range(4):
            old = w
            w = jnp.where(base, h, jnp.minimum(w, jnp.maximum(h, w[g.nbr].min(-1) + tilt)))
        return w, jnp.any(w != old), s[2] + 1

    return jax.lax.while_loop(cond, body, (_bound(h, base, down, tilt), jnp.bool_(True), jnp.int32(0)))[0]


def steepest(w, base, g):
    """Next cell for water on the filled surface; base cells keep it."""
    drop = (w[:, None] - w[g.nbr]) / g.dist
    k = jnp.argmax(drop, -1)
    to = jnp.take_along_axis(jnp.asarray(g.nbr), k[:, None], 1)[:, 0]
    self = jnp.arange(w.shape[0], dtype=jnp.int32)
    return jnp.where(base | (drop.max(-1) <= 0), self, to).astype(jnp.int32)


def accumulate(down, x, q=None):
    """Sum of x over each cell and everything upstream of it, exact in log2(C) rounds of pointer doubling."""
    n = down.shape[0]
    q = 1e-3 if q is None else q
    ptr = jnp.where(down == jnp.arange(n), n, down)
    tot = x
    for _ in range(max(1, int(n - 1).bit_length())):
        tot = tot + segsum(tot, ptr, n, q)
        ptr = jnp.where(ptr < n, ptr[jnp.clip(ptr, 0, n - 1)], n)
    return tot


def river_length(down, dist_down):
    """km from each cell to the end of its river (sea or inland sink)."""
    n = down.shape[0]
    d = jnp.where(down == jnp.arange(n), 0.0, dist_down)
    ptr = down
    for _ in range(max(1, int(n - 1).bit_length())):
        d, ptr = d + d[ptr], ptr[ptr]
    return d


def down_dist(down, g):
    """km from a cell to the cell it drains to (0 for a sink)."""
    return jnp.where(g.nbr == down[:, None], g.dist, 0.0).max(-1)


def components(mask, g):
    """Lowest cell index of the connected patch each masked cell belongs to; -1 elsewhere."""
    n = mask.shape[0]
    self = jnp.arange(n, dtype=jnp.int32)

    def body(s):
        lab, _ = s
        new = jnp.where(mask, jnp.minimum(lab, jnp.where(mask[g.nbr], lab[g.nbr], n).min(-1)), n)
        new = jnp.where(mask, new[jnp.clip(new, 0, n - 1)], n)
        return new, jnp.any(new != lab)
    lab = jax.lax.while_loop(lambda s: s[1], body, (jnp.where(mask, self, n), jnp.bool_(True)))[0]
    return jnp.where(mask, lab, -1)


def patch_area(mask, g):
    """km2 of the connected patch each masked cell belongs to; 0 elsewhere."""
    lab = components(mask, g)
    return jnp.where(mask, segsum(jnp.asarray(g.area), lab, mask.shape[0])[jnp.clip(lab, 0)], 0.0)


def reroute(land, g):
    """New `down` after the ground has been changed (god edits, eruptions). Sea cells are sinks, and an inland
    sink that already gathers water from a wide country stays one while it is still the lowest ground around it."""
    h = land.height
    n = h.shape[0]
    self = jnp.arange(n, dtype=jnp.int32)
    # A hollow with a small catchment (on seabed laid bare, say) brims over and drains like any other ground.
    fed = accumulate(land.down, jnp.asarray(g.area)) > BASIN_KM2
    basin = (land.down == self) & fed & (h >= 0) & (h < h[g.nbr].min(-1))
    # A world with no sea at all still needs somewhere for water to end up.
    base = (h < 0) | basin | (self == jnp.argmin(h))
    # A quarter of the fall that `init` leaves everywhere, so ground nobody touched keeps the rivers it has.
    return land.replace(down=steepest(fill(h, base, g, _tilt(n) * 0.25, land.down), base, g))


def _tilt(n):
    """Metres of fall per step across flat ground, uneven so that rivers on plains wander."""
    x = jnp.arange(n, dtype=jnp.uint32) * jnp.uint32(2654435761)
    x = ((x ^ (x >> 15)) * jnp.uint32(0x2C1B3C6D)) >> 16
    return 0.02 + 0.18 * x.astype(jnp.float32) / 65536.0
