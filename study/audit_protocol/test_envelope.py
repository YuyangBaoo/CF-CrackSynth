"""Independent exact, enumeration and adversarial tests for the paired R1 bounds.
Uses no inspection or training data. Run with Python 3.11+ and NumPy, SciPy.
"""

import sys, itertools as it, math, random
import numpy as np
from fractions import Fraction as F
import rank_envelope as r


def r1(scores, areas, positive, Nneg=None):
    # Reference implementation on the FULL ranking, including every tie.
    if Nneg is None:
        Nneg = sum(areas) - sum(positive)
    budget = F(int(Nneg), 100)
    tally = {}
    for s, w, p in zip(scores, areas, positive):
        a, b = tally.get(s, (0, 0))
        tally[s] = (a + int(w) - int(p), b + int(p))
    hits = 0
    for _, (d, c) in sorted(tally.items(), reverse=True):
        if budget < d:
            return (hits + c * budget / d) / (sum(map(int, areas)) - int(Nneg))
        hits += c
        budget -= d
    raise AssertionError("missing negatives")


def scenario(x, y, w, labels, all_completions=True):
    N = sum(w)
    B = N - sum(labels)
    if B <= 0 or B == N:
        return 0
    wt = np.array(w, np.int64)
    records = []
    for s in [x, y]:
        observed = set()

        def query(j):
            assert observed.isdisjoint(j)
            # No peek. Every newly requested group is necessary even if all
            # earlier requested cells in this batch turn negative.
            smallest = min(s[k] for k in j)
            prior = sum(w[k] - labels[k] for k in observed)
            assert prior + sum(w[k] for k in j if s[k] > smallest) <= N // 100
            observed.update(j)
            return np.asarray(labels, np.int64)[j]

        tail = r.prefix(np.array(s, np.float64), wt, query)
        assert set(tail.ids) == set(k for k in range(len(s)) if w[k] and s[k] >= min(tail.scores))
        assert observed == set(tail.ids)
        records.append(tail)
    curves = [r.Curve.build(t) for t in records]
    used = r.join(records, N)
    lo, hi = r.possible(used, N)
    assert lo <= B <= hi
    v = r.bounds(*curves, N, lo, hi)
    delta = r1(x, w, labels) - r1(y, w, labels)
    assert F(v["lo"]) <= delta <= F(v["hi"])
    assert v["separate_lo"] <= v["lo"] + 2.01e-6 / (N - hi) and v["separate_hi"] >= v[
        "hi"
    ] - 2.01e-6 / (N - hi)
    assert curves[0].exact(B) / (N - B) == r1(x, w, labels)
    assert curves[1].exact(B) / (N - B) == r1(y, w, labels)
    if not all_completions:
        return 0
    known = [int(i) in set(used.ids) for i in range(len(w))]
    possible = []
    for z in it.product(*(range(t + 1) if not use else [p] for t, p, use in zip(w, labels, known))):
        if sum(z) in (0, N):
            continue
        possible.append(r1(x, w, z) - r1(y, w, z))
    assert F(v["lo"]) <= min(possible) <= F(v["lo"]) + F(21, 10_000_000) / (N - hi) + F(1, 10**13)
    assert (
        max(possible) <= F(v["hi"]) <= max(possible) + F(21, 10_000_000) / (N - hi) + F(1, 10**13)
    )
    return len(possible)


def orderings(n):
    return [a for a in it.product(range(n), repeat=n) if set(a) == set(range(max(a) + 1))]


def exhaustive(n):
    order = orderings(n)
    full = worlds = 0
    for x, y in it.combinations_with_replacement(order, 2):
        for labels in it.product(range(2), repeat=n):
            if min(labels) == max(labels):
                continue
            worlds += scenario(x, y, [1] * n, labels)
            full += 1
    print("enumerated", n, len(order), full, worlds, flush=True)


def randomized(n):
    g = random.Random(150818)
    for step in range(n):
        sz = g.randint(2, 9)
        s, t = [[g.randrange(1, sz + 1) for _ in range(sz)] for _ in range(2)]
        w = [g.randint(0, 4 if step % 4 == 0 else 98) for _ in range(sz)]
        p = [g.randint(0, i) for i in w]
        scenario(s, t, w, p, step % 4 == 0 and sz <= 6)
    print("weighted and tied", n, flush=True)


def jumps(n):
    # Work with whole score groups. The interpolation is linear between boundaries.
    g = random.Random(10)
    hits = 0
    for j in range(n):
        ns = [0, 0]
        pairs = []
        for k in range(2):
            a, b = [
                np.array([0] + [g.randrange(7) for _ in range(8)], np.int64).cumsum()
                for _ in range(2)
            ]
            if a[-1] < 3:
                break
            pairs.append(r.Curve(a, b))
            ns[k] = int(a[-1])
        if len(pairs) < 2:
            continue
        a, b = pairs
        N = min(ns) * 100
        lo = g.randint(1, N // 2)
        hi = g.randint(N // 2, N - 1)
        c = r.bounds(a, b, N, lo, hi)
        z = [(a.exact(u) - b.exact(u)) / (N - u) for u in range(lo, hi + 1)]
        assert F(c["lo"]) <= min(z) <= F(c["lo"]) + 2.01e-6 / (N - hi) + 1e-12
        assert max(z) <= F(c["hi"]) <= max(z) + 2.01e-6 / (N - hi) + 1e-12
        hits += len(z)
    print("all integer budgets checked", hits, flush=True)


def large():
    for x, y in [([0, 1], [1, 0]), ([1, 1], [0, 0]), ([0, 1], [0, 1])]:
        scenario(x, y, [3_900_000_000, 4_010_000_000], [1_951_400_127, 2_127_756_282], False)
    g = np.random.default_rng(46)
    for i in range(12):
        n = 200_000
        s = g.standard_normal(n).astype("f")
        if i % 3 == 0:
            s = np.round(s, 2)
        w = g.integers(0, 5, size=n, dtype="u2")
        lbs = g.binomial(w, 0.02 + 0.08 * i).astype("u2")
        all_ids = []

        def get(x):
            all_ids.extend(x.tolist())
            return lbs[x]

        v = r.prefix(s, w, get)
        assert np.array_equal(np.sort(all_ids), np.flatnonzero((w > 0) & (s >= v.scores[-1])))
        assert np.all(v.hits == lbs[v.ids])
    print("large ties and repeated partition checks passed", flush=True)


def ci():
    from scipy.stats import binom

    for n in [5, 49, 2048]:
        k = np.arange(n + 1)
        u, v = np.array([r.probe_interval(12345678, j, n, 0.025) for j in k]).T
        for x in np.linspace(1, 12345677, 41, dtype=int):
            coverage = binom.pmf(k, n, x / 12345678)[(u <= x) & (v >= x)].sum()
            assert coverage > 0.975 - 1e-9
    print("same total interval, binomial coverage checked", flush=True)


if __name__ == "__main__":
    randomized(500)
    large()
    ci()
    exhaustive(3)
    jumps(20)
    if "full" in sys.argv:
        exhaustive(4)
        randomized(5000)
        jumps(250)
