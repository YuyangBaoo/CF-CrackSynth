"""Native hidden-area scores. Exact count interpolation at fixed false-positive rates."""

import numpy as np

from .audit import held_area
from .proposal import GRID, areas, cell_ids, tile_sum

MIN = -32768
NBIN = 65536


def counts(y, loc):
    """Uninspected positive and negative native pixels, grouped by display cell."""
    assert y.shape == tuple(loc.shape) and np.isin(y, [0, 1]).all()
    hidden = held_area(areas(loc.shape), loc.cell)
    positive = tile_sum(y, cell_ids(loc.shape)).astype(np.int64)
    measured = y.ravel()[loc.pixel].astype(np.int64)
    np.subtract.at(positive.ravel(), loc.cell, measured)
    assert (positive >= 0).all() and (positive <= hidden).all()
    return np.stack((positive, hidden - positive))


def far(tally, cell, r=4):
    """Discard all grid cells within Chebyshev radius r of any measured pixel."""
    from scipy.ndimage import maximum_filter

    seen = np.zeros((GRID, GRID), bool)
    seen.ravel()[cell] = True
    return tally * (~maximum_filter(seen, size=2 * r + 1, mode="constant"))


def histogram(tally, score):
    """Return positive, negative native counts from highest to lowest code."""
    if score.dtype != np.int16:
        raise ValueError("Expected an int16 code")
    if tally.shape != (2, *score.shape):
        raise ValueError("One code per grid cell")
    bins = (32767 - score.astype(np.int32)).ravel()
    return np.stack(
        [np.bincount(bins, weights=z.ravel(), minlength=NBIN).astype(np.int64) for z in tally]
    )


def ratio(a, b):
    return float(a / b) if b > 0 else None


def crossing(tp, fp, rate):
    """Cumulative counts. Include complete vertical segments at the target."""
    allowance = float(fp[-1]) * rate
    j = np.searchsorted(fp, allowance, side="right")
    if j == len(tp):
        return float(tp[-1])
    p, n = (int(tp[j - 1]), int(fp[j - 1])) if j else (0, 0)
    return float(p + (tp[j] - p) * ((allowance - n) / (fp[j] - n)))


def summary(hist):
    """Mean precision over positive labels, including the full score block of each."""
    assert hist.shape == (2, NBIN) and (hist >= 0).all()
    tp, fp = np.cumsum(hist, axis=1, dtype=np.int64)
    P, N = int(tp[-1]), int(fp[-1])
    a, b = int(tp[-MIN - 1]), int(fp[-MIN - 1])
    out = dict(
        pos=P,
        neg=N,
        tp=a,
        fp=b,
        miss=P - a,
        dice=ratio(2 * a, P + a + b),
        fpr=ratio(b, N),
        recall=ratio(a, P),
        precision=ratio(a, a + b),
        ap=ratio(hist[0] @ (tp / np.maximum(1, tp + fp)), P),
    )
    for name, rate in [("05", 0.005), ("1", 0.01), ("2", 0.02)]:
        t = crossing(tp, fp, rate) if N else 0.0
        out["r" + name] = ratio(t, P) if N else None
        out["p" + name] = ratio(t, t + rate * N) if P else None
    return out


def geometry(y, code, loc, *, distant=None):
    """Native skeleton and boundary matching, with measured centres removed from scoring."""
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize

    truth = np.ascontiguousarray(y, dtype=bool)
    pred = (code >= 0).ravel()[cell_ids(y.shape)]
    valid = np.ones_like(pred)
    valid.ravel()[loc.pixel] = False

    def outline(x):
        return (
            x & ~ndi.binary_erosion(x, structure=np.ones((3, 3), bool), border_value=0)
        ) & valid

    def skeleton(x):
        return skeletonize(x) & valid

    sp, st = skeleton(pred), skeleton(truth)
    bp, bt = outline(pred), outline(truth)
    rad = max(1, round(2 * np.sqrt(y.size) / GRID))

    def within(edge, ref):
        if not ref.any() or not edge.any():
            return 0
        from scipy.spatial import cKDTree

        dist, _ = cKDTree(np.argwhere(ref)).query(
            np.argwhere(edge), distance_upper_bound=rad + 1.0e-6
        )
        return int(np.sum(dist <= rad))

    def match(sp, st, bp, bt):
        return np.array(
            [
                (sp & truth).sum(),
                sp.sum(),
                (st & pred).sum(),
                st.sum(),
                within(bp, bt),
                bp.sum(),
                within(bt, bp),
                bt.sum(),
            ],
            np.int64,
        )

    complete = match(sp, st, bp, bt)
    if distant is None:
        return complete
    assert distant.shape == pred.shape and not distant.ravel()[loc.pixel].any()
    # Compute the full skeletons and boundaries before censoring. The border
    # of the unexamined region must never be counted as a crack boundary.
    return np.stack((complete, match(sp & distant, st & distant, bp & distant, bt & distant)))


def combine(values):
    a, b, c, d, e, f, g, h = [int(x) for x in np.asarray(values).sum(axis=0)]

    def harmonic(u, v, w, x):
        if v + x == 0:
            return None
        return 2.0 * u * w / (u * x + w * v) if u * w else 0.0

    return {"cldice": harmonic(a, b, c, d), "bf1": harmonic(e, f, g, h)}
