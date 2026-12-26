"""What a handful of reruns allows one to say. Pure arithmetic, no simulation."""
import math

SURE = .05               # two-sided chance of a difference this large arising from luck alone, after allowing for several tests
LIKELY = .9              # how sure we want to be before saying "anyway" or "seldom"


def fisher(a, n, b, m):
    """Two-sided exact test: chance of counts at least this uneven if a of n and b of m came from one common rate."""
    k = a + b
    ways = lambda i: math.comb(n, i) * math.comb(m, k - i)
    here = ways(a)
    return sum(w for i in range(max(0, k - m), min(n, k) + 1) if (w := ways(i)) <= here * (1 + 1e-9)) / math.comb(n + m, k)


def ranks(a, b):
    """Two-sided exact rank test (ties share their rank): chance of two lists of numbers lying this far apart if they were
    drawn from one hat. Asks which list tends to be larger and is not fooled by a single wild rerun."""
    xs = sorted([*a, *b])
    if not a or not b or xs[0] == xs[-1]:
        return 1.
    twice = {}                                              # twice the shared rank, so that everything stays whole
    for i, x in enumerate(xs):
        lo, _ = twice.get(x, (i, i))
        twice[x] = lo, i
    r = [sum(twice[x]) + 2 for x in xs]
    ways = [{0: 1}] + [{} for _ in a]                       # ways[k][s]: subsets of k with rank sum s
    for v in r:
        for k in range(len(a), 0, -1):
            for t, c in ways[k - 1].items():
                ways[k][t + v] = ways[k].get(t + v, 0) + c
    mid = len(a) * (len(xs) + 1)
    off = abs(sum(sum(twice[x]) + 2 for x in a) - mid)
    return sum(c for t, c in ways[len(a)].items() if abs(t - mid) >= off) / math.comb(len(xs), len(a))


def bystander(k, n):
    """How often somebody picked at random would pass for the cause, at worst, if they pass whenever losing them does it and
    at most k of n others do it too. With the recorded dice one loss ends much the same way however often it is rerun, so
    any number of reruns without one person is one finding about one person: what counts is how rare such people are."""
    if n < 1:
        return 1.
    few = lambda s: s * sum(math.comb(n, i) * s ** i * (1 - s) ** (n - i) for i in range(k + 1))
    return max(few(i / 500) for i in range(1, 501))


def above(rate, k, n):
    """How sure k of n makes us that the true rate is above `rate`, starting from no opinion (all rates equally likely)."""
    return sum(math.comb(n + 1, i) * rate ** i * (1 - rate) ** (n + 1 - i) for i in range(k + 1))


def span(k, n):
    """Rates the count is consistent with (95%, Wilson)."""
    if not n:
        return 0., 1.
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max((mid - half) / (1 + z * z / n), 0.), min((mid + half) / (1 + z * z / n), 1.)


def holm(p, times=None):
    """Chances corrected for asking several things at once: {name: raw chance} -> {name: corrected}. The strongest finding
    pays for all questions, the next for those left, and so on. times: extra looks each question had, 1 if absent."""
    out, floor = {}, 0.
    paid = sorted((v * (times or {}).get(k, 1), k) for k, v in p.items())
    for i, (v, k) in enumerate(paid):
        floor = out[k] = max(floor, min(v * (len(paid) - i), 1.))
    return out


def judge(same_with, n_with, same_without, n_without, tests=1, flips=None, p=None):
    """Compare how often something happened again with nothing changed and with one thing changed.
    tests: how many comparisons were or could have been made for the same event (changes, outcomes, early looks); more of
    them mean more chances to be fooled.
    p: the chance already corrected, instead of `tests`.
    flips: in how many pairs of reruns that shared their dice the two arms ended differently.
    Returns {"verdict", "p"}; verdict is one of
        needed     clearly rarer once the thing is changed
        held_back  clearly commoner once it is changed
        anyway     no clear difference, and it happens more often than not without it
        untouched  every pair with the same dice ended alike: the change did not reach the event at all
        luck       no clear difference, and it seldom comes back even when nothing is changed
        unclear    none of these can be said"""
    if min(n_with, n_without) < 1:
        return {"verdict": "unclear", "p": 1.}
    p = min(fisher(same_with, n_with, same_without, n_without) * max(tests, 1), 1.) if p is None else p
    if p < SURE:
        v = "needed" if same_with * n_without > same_without * n_with else "held_back"
    elif above(.5, same_without, n_without) > LIKELY:
        v = "anyway"
    elif flips == 0 and n_without >= 8 and same_with > 0:
        v = "untouched"
    elif above(.35, same_with, n_with) < 1 - LIKELY and above(.35, same_without, n_without) < 1 - LIKELY:
        v = "luck"
    else:
        v = "unclear"
    return {"verdict": v, "p": float(f"{p:.3g}")}
