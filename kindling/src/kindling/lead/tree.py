"""Forest arithmetic on `leader[Q]` (row followed, -1 none). Everything is O(Q log depth) and integer-exact.

Why no cycle can ever appear: every relinking phase only adds edges along which a potential strictly rises.
For free choice the potential of a person is (this week's random key of their old tree, -old depth, own key);
old edges go one level up, new edges must raise it too (`legal`). For succession an heir takes the dead leader's
old position and every edge still points to a higher old position. Removing an edge is always safe.
"""
import jax
import jax.numpy as jnp

MAX_ROUNDS = 21          # pointer jumping doubles each round: enough for a 2^20 deep chain
BIG = jnp.iinfo(jnp.int32).max


def isum(x, seg, n):
    """Integer segment sum; ids outside 0..n-1 ignored."""
    ok = (seg >= 0) & (seg < n)
    return jax.ops.segment_sum(jnp.where(ok, x, 0), jnp.where(ok, seg, n), num_segments=n + 1)[:n]


def stats(leader):
    """root[Q], depth[Q] (0 at the top), rank[Q] (people below, all levels)."""
    Q = leader.shape[0]
    me = jnp.arange(Q, dtype=jnp.int32)
    up = leader >= 0
    first = (leader, jnp.where(up, leader, me), up.astype(jnp.int32), jnp.ones(Q, jnp.int32), jnp.int32(0))

    def body(s):
        p, root, hop, cnt, k = s
        cnt = cnt + isum(cnt, p, Q)
        hop = hop + hop[root]
        root = root[root]
        up = p >= 0
        return jnp.where(up, p[jnp.where(up, p, 0)], -1), root, hop, cnt, k + 1

    _, root, hop, cnt, _ = jax.lax.while_loop(lambda s: (s[0] >= 0).any() & (s[4] < MAX_ROUNDS), body, first)
    return root, hop, cnt - 1


def flow_down(leader, keep, own):
    """Solve x[i] = keep[i] * x[leader[i]] + (1 - keep[i]) * own[i] down every tree (roots: x = own)."""
    up = leader >= 0
    a = jnp.where(up, keep, 0.0)[:, None]
    first = (jnp.where(up, leader, -1), a, (1 - a) * own, jnp.int32(0))

    def body(s):
        p, a, b, k = s
        up = p >= 0
        q = jnp.where(up, p, 0)
        u = up[:, None]
        return (jnp.where(up, p[q], -1), jnp.where(u, a * a[q], a), jnp.where(u, b + a * b[q], b), k + 1)

    return jax.lax.while_loop(lambda s: (s[0] >= 0).any() & (s[3] < MAX_ROUNDS), body, first)[2]


def seg_argmax(score, seg, n, where):
    """Row with the highest score per segment (lowest row on ties), -1 if none."""
    ok = where & (seg >= 0) & (seg < n)
    s = jnp.where(ok, seg, n)
    v = jnp.where(ok, score, -jnp.inf)
    top = jax.ops.segment_max(v, s, num_segments=n + 1)
    row = jnp.arange(score.shape[0], dtype=jnp.int32)
    r = jax.ops.segment_min(jnp.where(ok & (v == top[s]) & (v > -jnp.inf), row, BIG), s, num_segments=n + 1)[:n]
    return jnp.where(r == BIG, -1, r)


def sorted_rows(key):
    """Stable order of a uint32 key. One integer key sorts several times faster than lexsort on CPU and GPU."""
    row = jnp.arange(key.shape[0], dtype=jnp.int32)
    return jax.lax.sort((key, row), num_keys=1, is_stable=True)[1]


def order_in(seg, score, n, where):
    """Sort members of each segment by falling score (score within -8..8, compared in steps of 16 / 2^(32 - bits of n)).
    Returns pos[Q] (place within the segment, BIG if not a member), roster[Q] (rows in order), start[n], count[n]."""
    ok = where & (seg >= 0) & (seg < n)
    s = jnp.where(ok, seg, n)
    free = min(32 - int(n).bit_length(), 24)
    low = (jnp.clip((8 - score) / 16, 0, 1) * (2 ** free - 1)).astype(jnp.uint32)
    roster = sorted_rows((s.astype(jnp.uint32) << free) | jnp.where(ok, low, 0))
    count = isum(jnp.ones_like(s), s, n)
    start = jnp.cumsum(count) - count
    ss = s[roster]
    place = jnp.arange(s.shape[0], dtype=jnp.int32) - jnp.append(start, 0)[ss]
    pos = jnp.zeros_like(roster).at[roster].set(jnp.where(ss < n, place, BIG))
    return pos, roster, start, count


def order_pairs(a, b, na, nb):
    """Stable order by (a, b) for ints 0 <= a <= na, 0 <= b < nb."""
    if int(na).bit_length() + int(nb).bit_length() <= 32:
        return sorted_rows((a.astype(jnp.uint32) << int(nb).bit_length()) | b.astype(jnp.uint32))
    r = sorted_rows(b.astype(jnp.uint32))
    return r[sorted_rows(a[r].astype(jnp.uint32))]


def admit(want, score, room, where):
    """Each leader takes its best-scoring applicants while it has room."""
    pos, *_ = order_in(want, score, want.shape[0], where)
    return where & (want >= 0) & (pos < room[jnp.clip(want, 0)])


def legal(i, c, root, depth, tree_key, own_key):
    """May row i be linked under row c without any chance of a cycle, whatever everyone else does this week?"""
    same = root[i] == root[c]
    ki, kc = tree_key[root[i]], tree_key[root[c]]
    inside = (depth[c] < depth[i]) | ((depth[c] == depth[i]) & (own_key[c] > own_key[i]))
    return (c >= 0) & (c != i) & jnp.where(same, inside, kc > ki)


def mix(a, b, salt):
    """Deterministic uint32 hash of two int arrays and a salt."""
    h = (jnp.asarray(a).astype(jnp.uint32) * jnp.uint32(0x9E3779B1)) ^ jnp.uint32(salt)
    h = (h ^ (h >> 15)) * jnp.uint32(0x85EBCA77)
    h = h ^ (jnp.asarray(b).astype(jnp.uint32) * jnp.uint32(0xC2B2AE3D))
    h = (h ^ (h >> 13)) * jnp.uint32(0x27D4EB2F)
    h = (h ^ (h >> 16)) * jnp.uint32(0x165667B1)
    return h ^ (h >> 15)


def unit(a, b, salt):
    """Hash to [0, 1)."""
    return (mix(a, b, salt) >> 8).astype(jnp.float32) / 16777216.0
