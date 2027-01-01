"""Other-photo thresholds and two review queues. No reference labels needed."""

import numpy as np
from numpy.testing import assert_array_equal as eq


def nearest(hist, target):
    assert target >= 0
    if target == 0:
        return 32768, 0
    area = hist.cumsum(dtype=np.int64)
    assert 0 <= target <= area[-1]
    j = int(np.searchsorted(area, target, side="left"))
    high = int(area[j])
    low = int(area[j - 1]) if j else 0
    if target - low <= high - target:
        return 32768 - j, low
    return 32767 - j, high


def apply_lot(base, update, area):
    """Three arrays with shape (photos, H, W) for one lot and one fit.
    base and update are *signed int16 logit codes*, positive at code >= 0.
    area gives unchecked native-pixel counts per cell, from point locations alone.
    The larger cutoff wins a tie in marked area. A singleton lot uses cutoff zero.
    """
    base, update, area = map(np.asarray, (base, update, area))
    assert base.ndim == 3 and base.shape == update.shape == area.shape
    assert base.dtype == update.dtype == np.int16
    assert area.dtype.kind in "iu" and np.min(area) >= 0
    area = area.astype(np.int64)
    q = np.stack(
        [
            np.bincount(32767 - z.astype("i4").ravel(), weights=w.ravel(), minlength=65536).astype(
                "i8"
            )
            for z, w in zip(update, area, strict=True)
        ]
    )
    h = q.sum(0)
    mark = np.sum(area * (base >= 0), axis=(1, 2))
    cap = mark.sum()
    cut = np.array(
        [
            nearest(h - x, int(cap - v))[0] if len(q) > 1 else 0
            for x, v in zip(q, mark, strict=True)
        ],
        "i4",
    )
    return cut, update.astype("i4") >= cut[:, None, None]


def pairs(mask, other):
    # Each horizontal run belongs to one connected region. Adjacent rows can touch by a corner.
    # A retained run has a component with a positive intersection somewhere in the other mask.
    n0 = mask.shape[1]
    v = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    y, x = np.nonzero(v > 0)
    end = np.where(v < 0)[1] - 1
    n = len(y)
    if n == 0:
        return np.zeros_like(mask)
    support = np.cumsum(other, axis=1, dtype=np.int16)
    flag = support[y, end] != np.where(x > 0, support[y, x - 1], 0)
    yy = y.tolist()
    xx = x.tolist()
    ee = end.tolist()
    par = list(range(n))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    j = 0
    for i in range(n):
        while j < i and (yy[j] < yy[i] - 1 or (yy[j] == yy[i] - 1 and ee[j] < xx[i] - 1)):
            j += 1
        a = j
        while a < i and yy[a] == yy[i] - 1 and xx[a] <= ee[i] + 1:
            par[root(a)] = root(i)
            a += 1
    lab = np.fromiter((root(i) for i in range(n)), np.int64, count=n)
    keep = np.bincount(lab[flag], minlength=n)[lab] > 0
    out = np.zeros((mask.shape[0], n0 + 1), "i1")
    out[y[keep], x[keep]] = 1
    out[y[keep], end[keep] + 1] = -1
    return np.cumsum(out[:, :-1], 1, dtype="i2") > 0


def simple(a, b):
    import collections

    out = np.zeros_like(a)
    stack = collections.deque(zip(*np.nonzero(a & b)))
    while stack:
        i, j = stack.pop()
        if out[i, j]:
            continue
        out[i, j] = True
        for y in range(max(i - 1, 0), min(i + 2, a.shape[0])):
            for x in range(max(j - 1, 0), min(j + 2, a.shape[1])):
                if a[y, x] and not out[y, x]:
                    stack.append((y, x))
    return out


def test():
    rng = np.random.default_rng(69)
    for m in range(205):
        a = rng.random((25, 30)) < m / 203
        b = rng.random((25, 30)) < 0.07
        for p, q in [(a, b), (b, a)]:
            eq(simple(p, q), pairs(p, q))
    print("Pair membership verified", 410, flush=True)


def first_queue(decoder, updated, area):
    """Input is two Boolean maps for one photo and its area grid. Return priorities only."""
    a = np.asarray(decoder, bool) & (area > 0)
    b = np.asarray(updated, bool) & (area > 0)
    return pairs(a, b), pairs(b, a)


if __name__ == "__main__":
    test()
