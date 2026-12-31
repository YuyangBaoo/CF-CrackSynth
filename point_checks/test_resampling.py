"""Compare compact lot replay with fresh, explicit ranking on each resample."""

import numpy as np

from .resampling import certificate, estimate_mae, indices, interval, lotmean
from .scores import NBIN, summary


def run():
    r = np.random.default_rng(15)
    tests = 0
    for n in (2, 7, 19):
        weight = indices("pave", n, 200)
        h = np.zeros((n, 2, NBIN), dtype=np.uint32)
        # Unequal positive totals, many ties, empty bins and vertical segments.
        cols = np.sort(r.choice(NBIN, 60, replace=False))
        h[:, :, cols] = r.integers(0, 6, (n, 2, len(cols)))
        h[:, 1, cols[1:5]] = 0
        h[:, 1, cols[0]] = 1
        h[:, 1, -1] += 1000
        h[:, 0, cols[1:4]] = 15
        curve, record = certificate(h, weight)
        for expected, weights in zip(curve, weight):
            merged = np.einsum("i,ijk->jk", weights, h, dtype=np.int64)
            actual = summary(merged)["r1"]
            np.testing.assert_allclose(expected, actual, atol=1.0e-13, rtol=1.0e-13)
            tests += 1
        assert record["blocks"].shape[2] < NBIN
        ids = r.permutation(np.arange(n * 5) % n)
        area = r.integers(1000, 4000, len(ids))
        err = r.normal(-2, 40, len(ids))
        per = lotmean(ids, area, err)
        slow = [1.0e4 * err[ids == j].sum() / area[ids == j].sum() for j in range(n)]
        np.testing.assert_allclose(per, slow, rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(
            estimate_mae(per, weight), [np.abs(np.repeat(slow, t)).mean() for t in weight]
        )
        assert len(interval(curve)) == 3
    print("Explicit rank and paired lot tests passed", tests)


if __name__ == "__main__":
    run()
