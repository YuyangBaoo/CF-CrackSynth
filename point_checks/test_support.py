"""Independently check the joint observation condition on small finite designs.

Each local term leaves only site i unmarked, only on draw s, and only if
rule(y on h) is true. Finite sums of terms cover arbitrary response rules
on all sites, using arbitrary allowed label sets h contained in each draw.
No external images, weights or independence of sampling sites are used.
"""

from collections import Counter
from fractions import Fraction
from itertools import product


def subsets(mask):
    return [k for k in range(mask + 1) if mask & k == k]


def observed_terms(s):
    # All square-free multilinear monomials in the observed labels are accessible.
    return set(subsets(s))


def ordinal(y, h):
    out = 0
    while h:
        bit = h & -h
        out = out * 2 + int(bool(y & bit))
        h -= bit
    return out


def difference(t, h):
    # Mixed finite difference with outside coordinates fixed to zero.
    return sum(t[k] * (-1) ** ((h ^ k).bit_count()) for k in subsets(h))


def check():
    n = 3
    total = Counter()
    worlds = list(range(2**n))
    for law in range(1, 2 ** (2**n)):
        total["designs"] += 1
        samples = [k for k in worlds if law & (1 << k)]
        weights = {k: 1 + k for k in samples}
        norm = sum(weights.values())
        available = set.union(*(observed_terms(k) for k in samples))
        for s in samples:
            for b in range(n):
                i = 1 << b
                if i & s:
                    continue
                for h in subsets(s):
                    joint = h | i
                    donors = [k for k in samples if (k & joint) == joint]
                    support_ok = len(donors) > 0
                    total["available" if support_ok else "excluded"] += 1
                    failed = False
                    for rule in product((0, 1), repeat=2 ** h.bit_count()):
                        total["label_rules"] += 1
                        t = [
                            weights[s] * int(bool(y & i)) * rule[ordinal(y, h)] for y in worlds
                        ]
                        visible = all(
                            difference(t, x) == 0 for x in worlds if x not in available
                        )
                        if not visible:
                            failed = True
                        if support_ok:
                            assert visible
                            denom = sum(weights[k] for k in donors)
                            for y in worlds:
                                report = sum(
                                    Fraction(weights[k] * t[y & k], norm * denom)
                                    for k in donors
                                )
                                assert report == Fraction(t[y], norm)
                            total["expectations"] += len(worlds)
                        elif rule == (0,) * (len(rule) - 1) + (1,):
                            assert not visible and difference(t, joint) == weights[s]
                    assert failed == (not support_ok)
    assert total["designs"] == 255
    assert total["available"] + total["excluded"] == 3456
    return total


if __name__ == "__main__":
    print(dict(check()))
