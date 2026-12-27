"""Names from numbers. A folk's hue sits on a ring of twelve speech styles; a name draws each syllable from the two
styles nearest its folk, in proportion to closeness. Cousins therefore sound alike and a people that drifts apart
slowly starts to sound different, with no sudden border anywhere on the ring.

Pure functions of their arguments: the same uid, folk and seed always give the same name. Two uids can get the same one;
`unused` then goes on to the next name of the later one.
"""
import functools
import itertools
import math

# onsets | vowels | middles between syllables | endings of a person | endings of a place | endings of a people
_STYLES = [tuple(tuple(p.split()) for p in s.split("|")) for s in (
    "l m n v s r el al il |a e i ia ie|l r n m v ll |iel ara enna is iva elle|avel iara orel emy|ari ien elin",
    "k g kr dr th gr b t|o u a|rk g rd k th zg|ok ur ak orn und a|gard uk goth or|ur og rakh",
    "h k l m n p w t|a o i u e|l k n m h p|ani oa ulu eki ao ila|anoa ulua iki onu|ana olu ai",
    "s sk sv h br st fr j|i e y a o|nd l r sk v lm|run mar vig dis ulf a|vik holm sund ey|ing sker mar",
    "z sh t d j q r kh|a i u|sh z r m d j|ir an ush azi im een|abad ir ashan iz|ani iri azim",
    "ch t x n p c m tl|a i o e|tl x c ch l t|ac itl oche in atl eca|tlan apa ixco uac|eca atl ini",
    "b f p w d t h m|e o u a i|dd ll bb mb nt rr|er o bin ett ow umble|ton wick ford bury|er ow ley",
    "y n d m t g ny mb|a o e u|nd mb ng l d b|ade o umi eso anda i|ande ongo ubu ema|anda oro ume",
    "gw c ll rh br t d m|y e a w|n dd nn r ll s|wen an ys ed ion ar|aer wy annon iog|ych wyr edd",
    "s k t m n h r y|a i u e o|k s m r t n|ko ro mi shi ta e|gawa saki mori no|jin ra ki",
    "p v z d k m r sl|e o a i|v l z sl r j|a ek mir ov ena ka|ov itsa grad ina|ovar ani ezi",
    "ae o ph th d c l e|e a o i|ph n r l s th|eus one ias ope ora on|ossa ea polis ene|eans idai ori")]
N_STYLES = len(_STYLES)
_AVOID = ("fuck", "shit", "cunt", "nig", "fag", "rape", "nazi", "kkk", "cum", "dick", "cock", "tit", "piss", "slut",
          "whor", "anus", "anal", "sex", "porn", "jew", "gook", "chink", "spic", "kike", "hitl", "slave", "ass", "crap",
          "poo", "nip", "coon", "homo", "damn", "dyke", "retar", "arse", "turd", "nonc", "pedo", "sperm", "peni", "vagi")
_VOWEL = set("aeiouyw")
_M = (1 << 64) - 1


class _Dice:
    def __init__(self, *seed):
        self.s = 0x9E3779B97F4A7C15
        for x in seed:
            self.s = self._mix(self.s ^ (int(x) & _M))

    @staticmethod
    def _mix(z):
        z = (z + 0x9E3779B97F4A7C15) & _M
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M
        return z ^ (z >> 31)

    def unit(self):
        self.s = self._mix(self.s)
        return (self.s >> 11) / (1 << 53)

    def pick(self, seq):
        return seq[int(self.unit() * len(seq))]


@functools.lru_cache(maxsize=256)
def _ring(seed):
    """Which style sits where on this planet's ring: planets differ in who sounds like whom."""
    d, left, out = _Dice(seed, 77), list(range(N_STYLES)), []
    while left:
        out.append(left.pop(int(d.unit() * len(left))))
    return tuple(out)


def _style(d, folk, seed):
    folk = float(folk)
    x = (folk % 1.0 if math.isfinite(folk) else 0.) * N_STYLES
    lo = int(x)
    r = _ring(seed)
    # squared so that a folk near a style keeps to it
    f = x - lo
    w = f * f / (f * f + (1 - f) * (1 - f))
    return _STYLES[r[(lo + (d.unit() < w)) % N_STYLES]]


def _join(a, b):
    """Add b to a without a pile of vowels, a triple letter or a stump of consonants."""
    if a and b:
        if a[-1] == b[0]:
            b = b[1:]
        elif a[-1] in _VOWEL and b[0] in _VOWEL and len(a) > 1 and a[-2] in _VOWEL:
            a = a[:-1]
        elif len(a) > 1 and a[-1] not in _VOWEL and a[-2] not in _VOWEL and b[0] not in _VOWEL:
            a = a[:-1]
    return a + b


def _word(kind, uid, folk, seed, ending, long, again=0):
    """again: how many earlier names were already taken by others."""
    for salt in range(20 * again, 20 * again + 20):
        d = _Dice(seed, kind, uid, salt)
        s = _style(d, folk, seed)
        w = _join(d.pick(s[0]), d.pick(s[1]))
        extra = 1 + (d.unit() < long)
        for _ in range(extra):
            s = _style(d, folk, seed)
            w = _join(w, d.pick(s[2]))
            if _ < extra - 1:
                w = _join(w, d.pick(s[1]))
        w = _join(w, d.pick(_style(d, folk, seed)[ending]))
        if 4 <= len(w) <= 10 and not any(x in w for x in _AVOID):
            break
    return w[0].upper() + w[1:]


@functools.lru_cache(maxsize=1 << 16)
def person(uid, folk=0.0, seed=0):
    return _word(1, uid, folk, seed, 3, .55)


@functools.lru_cache(maxsize=1 << 14)
def site(uid, folk=0.0, seed=0, again=0):
    return _word(2, uid, folk, seed, 4, .35, again)


@functools.lru_cache(maxsize=1 << 14)
def people(uid, folk=0.0, seed=0, again=0):
    """A whole people, e.g. 'the Tavelin'. uid is that of the person at the top when it first formed."""
    return "the " + _word(3, uid, folk, seed, 5, .2, again)


def unused(make, uid, folk, seed, taken):
    """The first name by `make` (site or people) that is not in `taken`."""
    return next(n for again in itertools.count() if (n := make(uid, folk, seed, again)) not in taken)


def planet(seed):
    d = _Dice(seed, 5)
    return _word(4, seed, d.unit(), seed, 4, .3)


def mineral(slot, seed=0):
    """Name for a rolled or made material slot; words such as 'ore' or 'metal' would claim more than we know."""
    d = _Dice(seed, slot, 6)
    w = _word(5, slot, d.unit(), seed, 4, 0.)
    while len(w) > 3 and w[-1].lower() in _VOWEL:
        w = w[:-1]
    return (w + d.pick(("ite", "ine", "ium", "ar", "ul"))).lower()
