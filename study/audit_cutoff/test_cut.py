"""Check worst-case counts and maximal complete levels against enumeration."""

import numpy as np
from rank_envelope import prefix, Curve
from survey_cut import rules


def run():
    rng = np.random.default_rng(631337)
    count = 0
    for it in range(2500):
        n = rng.integers(4, 180)
        raw = rng.integers(-4, 23, size=n).astype("f4")
        a = rng.integers(1, 50, size=n, dtype="i4")
        y = rng.binomial(a, rng.random()).astype("i4")
        N = int(a.sum())
        if y.sum() == 0 or y.sum() == N:
            continue
        t = prefix(raw, a, lambda idx: y[idx])
        path = Curve.build(t)
        lo = max(1, int(path.n[-1]))
        hi = min(N - 1, N - int(path.p[-1]))
        assert lo <= hi
        low = int(rng.integers(lo, hi + 1))
        high = min(hi, low + int(rng.integers(5, 150)))
        x = {
            "bounds": {
                "bare": {"negative_min": lo, "negative_max": hi},
                "shared": {"negative_min": low, "negative_max": high},
            }
        }
        rep = rules(t, path, N, x)
        r = rep["policies"]["verified"]
        assert 100 * r["fp"] <= low
        assert r["next_false"] is None or 100 * r["next_false"] > low
        mask = np.zeros(len(a), bool) if r["threshold"] is None else raw >= r["threshold"]
        assert y[mask].sum() == r["tp"] and (a[mask] - y[mask]).sum() == r["fp"]
        count += 1
        for b in (low, high, (high + low) // 2):
            mx = float((path.exact(b) - r["tp"]) / (N - b))
            assert -2e-14 <= mx <= rep["possible_regret"] + 2e-14
            assert r["tp"] / (N - b) >= rep["lower_recall"]
    print("Checked maximal complete score levels and recall loss", count)


if __name__ == "__main__":
    run()
