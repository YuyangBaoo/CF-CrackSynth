"""Check the sweep against a small independent calculation using exact fractions."""

import random
from bisect import bisect_left, bisect_right
from fractions import Fraction as F

import numpy as np
from allowance_sweep import compare


def hit(curve, t, right):
    x, y = curve
    k = (bisect_right if right else bisect_left)(x, t)
    return F(y[k - 1]) + F(t - x[k - 1], x[k] - x[k - 1]) * (y[k] - y[k - 1])


def reference(curves, a, b):
    grid = sorted({x for t in curves for x in t[0] if a < x < b} | {a, b})

    def delta(u, right):
        p, d, c = [hit(t, u, right) for t in curves]
        return p - d, p - c

    best = min(delta(b, True))
    share = F(0)
    for l, h in zip(grid, grid[1:]):
        dl, cl = delta(l, True)
        dh, ch = delta(h, False)
        x0 = F(0)
        x1 = F(1)
        for v, w in [(dl, dh), (cl, ch)]:
            if max(v, w) <= 0:
                x1 = F(0)
            elif v <= 0:
                x0 = max(x0, v / (v - w))
            elif w <= 0:
                x1 = min(x1, v / (v - w))
        share += max(F(0), x1 - x0) * F(h - l, b - a)
        cand = [F(0), F(1)]
        if dl - cl != dh - ch:
            t = (dl - cl) / (dl - cl - dh + ch)
            if 0 < t < 1:
                cand.append(t)
        for t in cand:
            best = max(best, min(dl * (1 - t) + dh * t, cl * (1 - t) + ch * t))
    return best, share


def check(curves, a, b):
    exact, fraction = reference(curves, a, b)
    got = compare([(np.array(x, dtype="i8"), np.array(y, dtype="i8")) for x, y in curves], a, b)
    assert abs(got["best"] - float(exact)) < 1e-10
    assert abs(got["share"] - float(fraction)) < 1e-10
    assert got["upper"] >= float(exact) - 1e-10
    return got


def test():
    # The best joint margin is strictly internal even though both endpoints lose.
    t = check([([0, 2, 10], [0, 2, 10]), ([0, 2, 10], [0, 3, 7]), ([0, 2, 10], [0, 0, 12])], 2, 9)
    assert t["best"] > 0 and t["start"] < 0 and t["end"] < 0 and t["crossings"] == 1
    # A cost-free vertical jump exactly at the right endpoint.
    t = check([([0, 2, 5, 5, 6], [0, 0, 0, 3, 3]), ([0, 2, 6], [0, 1, 1]), ([0, 6], [0, 0])], 2, 5)
    assert t["share"] == 0 and t["best"] == 2
    rng = random.Random(9187)
    for _ in range(1000):
        curves = []
        for _ in range(3):
            x = [0] + sorted(rng.randrange(19) for _ in range(10)) + [19]
            y = [0] + sorted(rng.randrange(17) for _ in range(11))
            curves.append((x, y))
        left, right = sorted(rng.sample(range(1, 19), 2))
        check(curves, left, right)
    print("Two boundary cases and 1,000 randomized rational checks passed")


if __name__ == "__main__":
    test()
