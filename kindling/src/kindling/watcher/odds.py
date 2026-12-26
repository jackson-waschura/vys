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


def judge(same_with, n_with, same_without, n_without, tests=1, flips=None):
    """Compare how often something happened again with nothing changed and with one thing changed.
    tests: how many changes were tried for the same event; more tries mean more chances to be fooled.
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
    p = min(fisher(same_with, n_with, same_without, n_without) * max(tests, 1), 1.)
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


def say(verdict, what, change, k1, n1, k0, n0, p=0.):
    """The finding in words. what: 'a split near Ovar'; change: 'without Tamsin' (reads after 'happened')."""
    a, b = f"{k1} of {n1}", f"{k0} of {n0}"
    counts = f"With nothing changed but luck, {what} came about in {a} reruns; {change}, in {b}."
    if verdict == "needed":
        end = (f"It did not happen once with that change, so it {'very likely' if p < .01 else 'probably'} hung on it." if k0 == 0 else
               "That change made it clearly less likely, though it could still happen.")
    elif verdict == "held_back":
        end = "That change made it clearly more likely: if anything, this was holding it back."
    elif verdict == "anyway":
        end = "It would probably have happened anyway."
    elif verdict == "untouched":
        end = "With the same luck it came out the same every time, so this had nothing to do with it as far as these reruns can tell."
    elif verdict == "luck":
        end = "It seldom happens again either way, so chance played a large part and these reruns cannot credit this."
    else:
        end = "The difference is no larger than luck can make, so these reruns do not settle it."
    return f"{counts} {end}"
