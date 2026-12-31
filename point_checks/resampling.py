"""Paired lot resampling with exact count crossings and compact replay tables."""

import numpy as np

from .design import NBOOT, resampling


def sequences(panel, records):
    """Alternate lots from the source file order. Keep partition, series and photo intact."""
    if panel == "afri":
        return np.asarray([r["lot"] for r in records], dtype=np.int64)
    import re
    from collections import defaultdict

    groups = defaultdict(list)

    def natural(x):
        return [int(v) if v.isdigit() else v.lower() for v in re.split(r"([0-9]+)", x)]

    for i, r in enumerate(records):
        groups[r["split"]].append(i)
    ids = np.full(len(records), -1, dtype=np.int64)
    g = 0
    for split in sorted(groups):
        order = sorted(groups[split], key=lambda i: natural(records[i]["image"]))
        for pick in np.array_split(order, max(1, round(len(order) / 32))):
            ids[pick] = g
            g += 1
    assert np.all(ids >= 0)
    return ids


def indices(panel, n, count=NBOOT):
    w = resampling(panel, n, count).astype(np.int64)
    return np.vstack((np.ones((1, n), dtype=np.int64), w))


def _weighted(cum, idx, w):
    # cum is score by lot. For each draw, read one cumulative column per lot.
    x = cum[idx]
    return np.einsum("bi,bi->b", x, w, dtype=np.int64)


def ranks(cumulative, totals, w):
    """1% FPR. cumulative has a leading bin one step before the first score."""
    pc, nc = cumulative
    pos, neg = np.asarray(totals, dtype=np.int64) @ w.T
    assert np.all(pos > 0) and np.all(neg > 0)
    lo = np.zeros(len(w), dtype=np.int64)
    hi = np.full_like(lo, len(nc) - 1)
    if np.any(_weighted(nc, lo, w) * 100 > neg) or np.any(_weighted(nc, hi, w) * 100 <= neg):
        raise ValueError("Required threshold outside replay range")
    while np.any(hi - lo > 1):
        mid = (lo + hi) // 2
        inside = 100 * _weighted(nc, mid, w) <= neg
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    a, b = _weighted(pc, lo, w), _weighted(nc, lo, w)
    p, q = _weighted(pc, hi, w), _weighted(nc, hi, w)
    t = a + ((neg - 100 * b) / (100.0 * (q - b))) * (p - a)
    return t / pos, lo, hi


def certificate(hist, w):
    """Carry the crossing bins, counts to their left and total class counts.

    hist axes are lot, class (positive, negative) and descending score bin.
    The table covers every bootstrap crossing and the pooled point estimate.
    """
    assert hist.shape[:2] == (w.shape[1], 2)
    cum = np.empty((2, hist.shape[2] + 1, len(hist)), np.int64)
    cum[:, 0] = 0
    np.cumsum(hist.transpose(1, 2, 0), axis=1, dtype=np.int64, out=cum[:, 1:])
    totals = cum[:, -1].copy()
    rates, lo, hi = ranks(cum, totals, w)
    begin = int(lo.min())
    end = int(hi.max())
    assert np.max(cum) < 2**32
    table = dict(
        left=cum[:, begin].astype("<u4"),
        blocks=hist[:, :, begin:end].astype("<u4"),
        offset=np.int64(begin),
        totals=totals.astype("<u4"),
    )
    check = replay(table, w)
    np.testing.assert_array_equal(check, rates)
    return rates, table


def replay(table, w):
    blocks = table["blocks"]
    cum = np.empty((2, blocks.shape[2] + 1, blocks.shape[0]), np.int64)
    cum[:, 0] = table["left"]
    np.cumsum(blocks.transpose(1, 2, 0), axis=1, dtype=np.int64, out=cum[:, 1:])
    cum[:, 1:] += cum[:, :1]
    return ranks(cum, table["totals"], w)[0]


def lotmean(ids, areas, delta, n=None):
    """Signed error per fixed 10,000 eligible pixels in each lot."""
    if n is None:
        n = int(np.max(ids)) + 1
    total = np.bincount(ids, weights=areas, minlength=n)
    assert (total > 0).all()
    return 10000.0 * np.bincount(ids, weights=delta, minlength=n) / total


def estimate_mae(errors, w):
    return np.einsum("i,ji->j", np.abs(errors), w) / w.shape[1]


def interval(x, level=0.975):
    q = (1.0 - level) / 2.0
    a = np.asarray(x)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite statistic")
    return [float(a[0]), *np.quantile(a[1:], [q, 1.0 - q], method="linear").tolist()]
