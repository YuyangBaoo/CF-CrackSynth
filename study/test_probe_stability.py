"""Brute force checks of the resampling diagnostic using small tied rankings."""

import itertools
import numpy as np

from probe_stability import Sign, assess, distribution, fixed_prefix
from rank_envelope import Curve, bounds, verdict


def test_intervals():
    # Enumerate *every* integer total in every tested interval and compare
    # the actual sign and the outward-rounded software decision.
    rng = np.random.default_rng(19091)
    checked = 0
    for _ in range(30):
        total = 639

        def curve():
            x = np.r_[0, np.sort(rng.integers(0, 8, 10)), 8]
            y = np.r_[0, rng.integers(0, 10, 11).cumsum()]
            return Curve(x, y)

        a, b = curve(), curve()
        z = np.arange(1, total, dtype=np.int64)
        truth = np.array([int(a.exact(i) > b.exact(i)) - int(a.exact(i) < b.exact(i))
                          for i in range(1, total)])
        left, right = np.sort(rng.choice(z, size=(100, 2)), axis=1).T
        table = Sign(a, b, 1, total - 1)
        positive, negative, maybe_p, maybe_n = table.query(left, right)
        pred = fixed_prefix(a, b, table, left, right, left, total, 1)
        for j, (l, h) in enumerate(zip(left.tolist(), right.tolist())):
            values = truth[l-1:h]
            v = verdict(bounds(a, b, total, l, h))
            assert int(positive[j]) <= int((values > 0).all()) <= int(maybe_p[j])
            assert int(negative[j]) <= int((values < 0).all()) <= int(maybe_n[j])
            assert v == pred["direction"][j]
            assert pred["point"][j] == (1 if truth[l-1] > 0 else -1)
            checked += 1
    return checked


def test_overlap():
    # Cells on the first six addresses have unit area. The other cells
    # have area two. The first four addresses cover both prefixes.
    N = 176
    label = np.arange(N) % 5 < 2
    B = N - int(label.sum())
    m = 2
    a = Curve(np.array([0, 2]), np.array([0, 2]))
    b = Curve(np.array([0, 0, 2]), np.array([0, 1, 1]))
    assert a.exact(B) > b.exact(B)
    base = {0, 1, 2, 3}
    record = dict(first="a", second="b", N=N,
                  tail=dict(area=4, known_pos=2, known_neg=2))
    d = distribution(N, B, m)
    result = assess(dict(a=a, b=b), record, B, 2, [d])[m]
    seen_counts = set()
    draw_counts = np.zeros(m + 1, int)
    for i, j in itertools.product(range(N), repeat=2):
        k = int(not label[i]) + int(not label[j])
        seen = base | {i, j}
        for t in (i, j):
            if t >= 6:
                seen.update([t // 2 * 2, t // 2 * 2 + 1])
        neg = sum(not label[t] for t in seen)
        seen_counts.add((k, neg, len(seen) - neg))
        draw_counts[k] += 1
    np.testing.assert_allclose(draw_counts / N**2, d["pmf"], rtol=1e-12)
    for k, neg, pos in seen_counts:
        l = max(neg, int(d["lo"][k]))
        h = min(N - pos, int(d["hi"][k]))
        answer = verdict(bounds(a, b, N, l, h)) if l <= h else 0
        estimate = max(neg, min(N - pos, int(d["point"][k])))
        point = a.exact(estimate) - b.exact(estimate)
        assert result["right"][k] <= (answer > 0) <= result["right_hi"][k]
        assert result["wrong"][k] <= (answer < 0) <= result["wrong_hi"][k]
        if result["point_right"][k]:
            assert point > 0
        if result["point_wrong"][k]:
            assert point < 0
    return int(draw_counts.sum())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    print("Checked", test_intervals(), "intervals and", test_overlap(), "ordered draw pairs.")
