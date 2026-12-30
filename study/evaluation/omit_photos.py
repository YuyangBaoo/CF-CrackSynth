"""Photograph deletion at a re-estimated 1% false-positive allowance.
An auxiliary diagnostic on locked predictions. It cannot replace a registered decision.
"""

import numpy as np
import itertools
from pathlib import Path
import area_rank as ar
import native_scores as ns


def extreme(v, k, maximum):
    """Min or max sum of signed residuals among sets retaining all but at most k images."""
    a = np.sort(np.asarray(v, dtype=np.int64))
    assert 0 <= k < len(a)
    base = int(a.sum())
    if not k:
        return base
    return base - int(np.minimum(a[:k], 0).sum() if maximum else np.maximum(a[-k:], 0).sum())


def envelope(hist, budgets):
    """Return per-image TP bounds at every possible recut. No assumption on deletion order.
    hist axis order is image, negative/positive, ascending monotone score bin.
    """
    n, dim, b = hist.shape
    assert dim == 2 and b > 0 and hist.dtype.kind in "iu" and min(budgets) >= 0
    n0, p0 = hist.sum(axis=2, dtype=np.int64).T
    assert max(budgets) < min(int((n0 > 0).sum()), int((p0 > 0).sum()))
    assert max(n0.max(), p0.max()) < 2**32
    neg = np.cumsum(hist[:, 0, ::-1], axis=1, dtype=np.uint32)

    def first(k, possible, array):
        # A strictly positive maximum means that at least one deletion has crossed.
        # A strictly positive minimum means that every deletion has crossed.
        lo = -1
        hi = b - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            v = 100 * array[:, mid].astype(np.int64) - n0
            if extreme(v, k, possible) > 0:
                hi = mid
            else:
                lo = mid
        return hi

    bounds = []
    for k in budgets:
        a = first(k, True, neg)
        z = first(k, False, neg)
        assert a <= z
        bounds.append((a, z))
    del neg
    # All positions before a are retained. All positions after z are excluded.
    # The entire first or last bin can be tied, so omit it for the lower bound and
    # count it for the upper bound. The registered ROC itself always refines on raw scores.
    ans = dict(P=p0, N=n0, budgets=np.array(budgets), boundaries=np.asarray(bounds))
    for k, (a, z) in zip(budgets, bounds):
        lo = hist[:, 1, ::-1][:, :a].sum(axis=1, dtype=np.int64)
        hi = hist[:, 1, ::-1][:, : z + 1].sum(axis=1, dtype=np.int64)
        assert np.all(lo <= hi) and np.all(hi <= p0)
        ans["lower_" + str(k)] = lo
        ans["upper_" + str(k)] = hi
    return ans


def calculate(raw, pos, tot, budgets):
    n = len(raw)
    idx = np.arange(n, dtype=np.int32)
    hist = ar.grouped_hist(raw, pos, tot, idx, n)
    w = np.ones((n + 1, n), dtype=np.int32)
    w[idx + 1, idx] = 0
    a, p, t = ar.coarse(hist, w, [0.01])
    result = envelope(hist, budgets)
    del hist
    q = a[0.01]
    pack = ar.gather(raw, pos, tot, idx, np.unique(q["code"]))
    report, loo = ar.refine(q, pack, w, p, t)
    assert np.isfinite(loo).all() and report["r"] == loo[0]
    result.update(loo=loo)
    return result


def contrast(x, y, k):
    # Each observation is the same pixel set for every fit. Average the 15 counts
    # first. The omitted image identities are allowed to vary adversarially across
    # the bounds but are always shared by the two predictions in the comparison.
    assert len(x) == len(y) > 0
    p = x[0]["P"]
    assert all(np.array_equal(p, r["P"]) and np.array_equal(x[0]["N"], r["N"]) for r in x + y)
    mean = lambda sets, key: np.mean([q[key] for q in sets], axis=0)
    lo = mean(x, "lower_" + str(k)) - mean(y, "upper_" + str(k))
    hi = mean(x, "upper_" + str(k)) - mean(y, "lower_" + str(k))
    assert np.all(lo <= hi)
    low = ns.loss_sensitivity(lo, p, k)["lower"]
    high = ns.loss_sensitivity(hi, p, k)["upper"]
    true = mean(x, "loo") - mean(y, "loo")
    assert low <= true.min() + 1e-11 and high >= true.max() - 1e-11
    return dict(
        at_most=k,
        point=float(true[0]),
        min_one=float(true[1:].min()),
        max_one=float(true[1:].max()),
        outer_low=float(low) - 1e-12,
        outer_high=float(high) + 1e-12,
    )


def brute(v, p, t):
    # Direct independent calculation at each raw unique logit including all ties.
    x = v.ravel()
    pos = p.ravel().astype(np.int64)
    neg = t.ravel().astype(np.int64) - pos
    b = int(neg.sum())
    rest = b
    hit = 0
    for score in sorted(set(x), reverse=True):
        m = x == score
        cnt = int(neg[m].sum())
        fg = int(pos[m].sum())
        if 100 * cnt <= rest:
            rest -= 100 * cnt
            hit += fg
        else:
            hit += fg * rest / (100 * cnt)
            return hit / float(pos.sum())
    raise ArithmeticError("class absent")


def test():
    rng = np.random.default_rng(8725)
    checks = 0
    for n in (4, 5, 6, 8):
        for mode in ("unique", "tied", "constant", "compressed", "extreme"):
            t = rng.integers(1, 40, size=(n, 3, 4), dtype=np.uint16)
            p = (t * rng.uniform(0, 1, size=t.shape)).astype(np.uint16)

            def scores():
                raw = rng.normal(0, 2, size=t.shape)
                if mode == "tied":
                    raw = np.round(raw)
                if mode == "constant":
                    raw[:] = 2
                if mode == "compressed":
                    raw *= 0.00005
                if mode == "extreme":
                    raw *= 100
                return raw.astype(np.float32)

            a, b = scores(), scores()
            x, y = [calculate(v, p, t, [1, 2, 3]) for v in [a, b]]
            for k in (1, 2, 3):
                bound = contrast([x], [y], k)
                exact = []
                for m in range(k + 1):
                    for removed in itertools.combinations(range(n), m):
                        keep = np.ones(n, bool)
                        keep[list(removed)] = False
                        pa, pb = [brute(z[keep], p[keep], t[keep]) for z in [a, b]]
                        for iv, iresult in [(pa, x), (pb, y)]:
                            den = p[keep].sum()
                            assert iresult["lower_" + str(k)][keep].sum() / den <= iv + 1e-12
                            assert iresult["upper_" + str(k)][keep].sum() / den >= iv - 1e-12
                        if m <= 1:
                            j = removed[0] + 1 if m else 0
                            assert max(abs(x["loo"][j] - pa), abs(y["loo"][j] - pb)) < 1e-12
                        assert bound["outer_low"] <= pa - pb <= bound["outer_high"]
                        exact.append(pa - pb)
                        checks += 1
                if k == 1:
                    assert (
                        abs(min(exact[1:]) - bound["min_one"]) < 1.0e-12
                        and abs(max(exact[1:]) - bound["max_one"]) < 1.0e-12
                    )
    print(
        "Verified",
        checks,
        "paired deletion and recut cases, including ties, single-bin data and clamped tails.",
    )


if __name__ == "__main__":
    test()
