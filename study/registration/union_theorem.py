"""Exact finite checks for two interventions on an image with unknown native positives.
No training data, dependencies or float arithmetic. Run python union_theorem.py.
"""

from itertools import product, permutations
from math import factorial
from fractions import Fraction
from collections import Counter
import json


def valid(x, z, a, b):
    return x >= a and z >= b and (a or b or x == z)


def feasible():
    n = 0
    for a, b in product([0, 1], repeat=2):
        possible = {(a | y, b | y) for y in [0, 1]}
        assert {x for x, z in possible} == {x for x in [0, 1] if x >= a}
        assert {z for x, z in possible} == {z for z in [0, 1] if z >= b}
        for x, z in product([0, 1], repeat=2):
            assert bool(valid(x, z, a, b)) == ((x, z) in possible)
            n += 1
        if not (a or b):
            assert len(possible) == 2 and (1, 0) not in possible
    return n


def enumeration(n):
    N = 1 << n
    full = N - 1
    triples = total = strict = native = 0
    for b in range(N):
        m = (full ^ b).bit_count()
        perms = [
            p
            for p in permutations(range(n))
            if all((((b >> i) ^ (b >> j)) & 1) == 0 for i, j in enumerate(p))
        ]
        assert len(perms) == factorial(m) * factorial(n - m)
        for y in range(N):
            k = (y & ~b).bit_count()
            permed = [sum(((y >> j) & 1) << i for i, j in enumerate(p)) for p in perms]
            for a in range(N):
                untouched = full ^ (a | b)
                x = y | a
                h = (untouched & y).bit_count()
                u = untouched.bit_count()
                unary = (x ^ a).bit_count() + ((y | b) ^ b).bit_count()
                counts = []
                for y2 in permed:
                    z = y2 | b
                    bad = (x ^ z) & untouched
                    assert bad == ((y ^ y2) & untouched)
                    assert not ((a & ~x) | (b & ~z))
                    assert unary == (x ^ a).bit_count() + (z ^ b).bit_count()
                    d = bad.bit_count()
                    if n <= 4:
                        assert d == sum(
                            not valid(*[(t >> i) & 1 for t in (x, z, a, b)]) for i in range(n)
                        )
                    counts.append(d)
                assert counts[0] == 0 and min(counts) == 0
                assert max(counts) == min(h, m - k) + min(u - h, k)
                mu = Fraction(sum(counts), len(counts))
                var = Fraction(sum(d * d for d in counts), len(counts)) - mu * mu
                assert mu == (h + Fraction(k * (u - 2 * h), m) if m else 0)
                assert var == (
                    Fraction(k * (m - k) * (m * u - (u - 2 * h) ** 2), m * m * (m - 1))
                    if m > 1
                    else 0
                )
                triples += 1
                total += len(counts)
                strict += sum(v > 0 for v in counts)
                native += int(unary > 0)
    return dict(
        length=n,
        mask_triples=triples,
        assignments=total,
        strict=strict,
        tied=total - strict,
        unary_conflicts=native,
    )


def check():
    table = [enumeration(i) for i in range(1, 6)]
    return dict(
        binary_cases=feasible(),
        records=table,
        sums={k: sum(r[k] for r in table) for k in table[0] if k != "length"},
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
