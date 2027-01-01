"""Operating rule and design-based validation. No masks, only replies and map scores."""

import numpy as np
from point_checks.audit import held_area
from point_checks.proposal import areas


def nearest(hist, target):
    """Descending score codes. Resolve ties in favor of the smaller marked area."""
    assert target >= 0
    if target == 0:
        return 32768, 0
    cum = hist.cumsum(dtype=np.int64)
    assert target <= cum[-1]
    j = int(np.searchsorted(cum, target, side="left"))
    high = int(cum[j])
    low = int(cum[j - 1]) if j else 0
    if target - low <= high - target:
        return 32768 - j, low
    return 32767 - j, high


def area(site):
    return held_area(areas(site.shape), site.cell)


def hist(code, ar):
    bins = 32767 - code.astype("i4").ravel()
    return np.bincount(bins, weights=ar.ravel(), minlength=65536).astype("i8")


def calibrate(histogram, budget):
    """Control uses zero, which meets the calibration budget exactly."""
    if len(budget) == 1:
        return np.zeros(1, dtype="i4")
    total, goal = histogram.sum(0), int(budget.sum())
    return np.array([nearest(total - h, goal - b)[0]
                     for h, b in zip(histogram, budget, strict=True)], dtype="i4")


def audit(site, ans, hidden, base, update, omitted, cutoff):
    """Total extrapolation weights are evaluated at positive checks only.

    FP = marked area - unchecked positives + misses. The unknown positive
    total cancels for the difference. No fixed-cardinality design is assumed.
    """
    pos = np.flatnonzero(ans)
    p = site.pi[pos]
    w = (1.0 - p) / p
    cut = np.array([0, cutoff], dtype="i4")
    assert omitted.shape == (len(pos), 2)
    pair = np.stack((base, update), -1)
    marked = ((pair >= cut) * hidden[..., None]).sum((0, 1), dtype=np.int64)
    miss = w @ (omitted < cut)
    reused = w @ (pair.reshape(-1, 2)[site.cell[pos]] < cut)
    fp = marked + miss - sum(w)
    return np.array([*marked, *miss, *reused, *fp], dtype="f8")
