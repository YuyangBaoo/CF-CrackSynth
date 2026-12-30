"""Native-label area accounting and paired fixed-model inference.
A pixel center on the original photograph belongs to exactly one score cell.
The score grid does not resample or delete a reference label.
"""

from __future__ import annotations
import numpy as np

BINS = 65536


def owners(length, side=256):
    if not 1 <= length <= 100000 or side <= 0:
        raise ValueError("nonpositive or oversized grid")
    return np.minimum(side - 1, (2 * np.arange(length, dtype=np.int64) + 1) * side // (2 * length))


def area(h, w, side=256):
    return np.outer(
        np.bincount(owners(h, side), minlength=side), np.bincount(owners(w, side), minlength=side)
    )


def encode_mask(y, side=256):
    y = np.asarray(y)
    if y.dtype != np.bool_ or y.ndim != 2:
        raise ValueError("one binary native mask")
    h, w = y.shape
    yy = owners(h, side)
    xx = owners(w, side)
    pos = np.zeros((side * side,), np.int64)
    for n in range(0, h, 512):
        iy, ix = np.nonzero(y[n : n + 512])
        pos += np.bincount(yy[iy + n] * side + xx[ix], minlength=len(pos))
    pos = pos.reshape(side, side)
    assert int(pos.sum()) == np.count_nonzero(y)
    if int(pos.max()) > 65535:
        raise ValueError("cell overflow")
    return pos.astype(np.uint16)


def encode(scores):
    u = np.asarray(scores)
    if not (np.isfinite(u).all() and u.min() >= 0 and u.max() <= 1):
        raise ValueError("Invalid prediction")
    return np.rint(np.asarray(u, np.float64) * (BINS - 1)).astype(np.uint16)


def hist(idx, pos, tot):
    if idx.dtype != np.uint16 or idx.shape != pos.shape or idx.shape != tot.shape:
        raise ValueError("shape")
    iv = idx.ravel()
    if not np.all((tot >= pos) & (pos >= 0)):
        raise ValueError("label counts")
    h = np.stack([np.bincount(iv, weights=a.ravel(), minlength=BINS) for a in (tot - pos, pos)])
    assert np.all(h == h.astype(np.int64))
    return h.astype(np.int64)


def roc(g, budgets=(0.005, 0.01, 0.02)):
    if g.shape != (2, BINS) or g.min() < 0:
        raise ValueError("shape or signs")
    neg, pos = np.cumsum(g[:, ::-1], axis=1, dtype=np.int64)
    P, N = int(pos[-1]), int(neg[-1])
    if min(P, N) <= 0:
        raise ValueError("one class missing")
    ap = float(np.sum(g[1, ::-1] * 1.0 * pos / (pos + neg).clip(min=1)) / P)
    data = dict(P=P, N=N, ap=ap, cuts={})
    for b in budgets:
        tar = N * b
        j = int(np.searchsorted(neg, tar, "right"))
        fm = int(neg[j - 1]) if j else 0
        tm = int(pos[j - 1]) if j else 0
        w = (tar - fm) / int(neg[j] - fm)
        assert 0 <= w <= 1 and 0 < b < 1
        v = tm + w * (pos[j] - tm)
        data["cuts"][str(b)] = dict(
            bin=BINS - 1 - j,
            alpha=float(w),
            r=float(v / P),
            prec=float(v / (v + tar)),
            whole_r=tm / P,
            whole_fpr=fm / N,
        )
    return data


def mass_threshold(idx, t):
    return (idx > t["bin"]).astype(np.float64) + t["alpha"] * (idx == t["bin"])


def curves(per_group, draws=10000, seed=918721, budget=0.01, batch=768):
    """Exact histograms in score-bin order, one per sampling cluster. Kept at uint32 per cluster.
    Multiplicity and totals are computed in signed int64. Per-draw cutoff is found by binary search.
    """
    h = np.asarray(per_group)
    n = len(h)
    if n < 2 or h.shape != (n, 2, BINS) or h.dtype.kind not in ("i", "u") or h.min() < 0:
        raise ValueError("histogram shape")
    if h.sum(axis=2, dtype=np.int64).max() > 2**32 - 1:
        raise ValueError("one cluster exceeds uint32")
    counts = np.cumsum(h[:, :, ::-1].transpose(1, 2, 0), axis=1, dtype=np.uint32)
    counts = np.ascontiguousarray(counts)
    rng = np.random.default_rng(seed)

    def solve(w):
        N = w @ counts[0, -1].astype(np.int64)
        P = w @ counts[1, -1].astype(np.int64)
        if (N <= 0).any() or (P <= 0).any():
            raise ValueError("resampled endpoint undefined")
        target = N * budget

        def get(ci, idx):
            return np.einsum("ij,ij->i", w, counts[ci, idx], dtype=np.int64)

        lo = np.zeros(len(w), int)
        hi = np.full(len(w), BINS - 1, int)
        for _ in range(16):
            mid = (lo + hi) // 2
            higher = get(0, mid) > target
            hi = np.where(higher, mid, hi)
            lo = np.where(higher, lo, mid + 1)
        assert (lo == hi).all()
        prev = (lo - 1).clip(min=0)
        n0 = get(0, prev) * (lo > 0)
        p0 = get(1, prev) * (lo > 0)
        n1 = get(0, lo)
        p1 = get(1, lo)
        assert ((n0 <= target) & (target < n1)).all()
        return (p0 + ((target - n0) / (n1 - n0)) * (p1 - p0)) / P

    output = np.empty(draws + 1, float)
    output[0] = solve(np.ones((1, n), dtype=np.int64))[0]
    for first in range(0, draws, batch):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(draws - first, batch))
        output[1 + first : 1 + first + len(w)] = solve(w)
    return output


def loss_sensitivity(gains, weights, budget):
    """Worst fixed-decision difference remaining if an unknown group has <= budget images.
    Include only samples with a defined class denominator. This does not re-optimize cutoffs.
    """
    d, w = np.asarray(gains, np.float64), np.asarray(weights, np.float64)
    if not (
        len(w) == len(d)
        and w.ndim == 1
        and np.isfinite(d).all()
        and np.isfinite(w).all()
        and np.all(w >= 0)
        and np.all(np.abs(d) <= w + 1.0e-5)
    ):
        raise ValueError("weights")
    d = d[w > 0]
    w = w[w > 0]
    if not 0 <= budget < len(w):
        raise ValueError("must retain positive support")

    def minimum(x):
        lo = -1.0
        hi = 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            z = x - mid * w
            resid = z.sum() - (np.sort(z)[-budget:].clip(min=0).sum() if budget else 0.0)
            if resid < 0:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    if d.sum() > 0:
        acc = np.cumsum(np.sort(d)[::-1].clip(min=0))
        needed = min(len(w), int(np.searchsorted(acc, d.sum() - 1e-9)) + 1)
    else:
        needed = 0
    return dict(
        lower=minimum(d),
        upper=-minimum(-d),
        breakdown=needed,
        point=float(d.sum() / w.sum()),
        at_most=int(budget),
    )


def inspection(prob, pos, grid=16):
    """Inspect the highest mean score cell on a nominated photograph. Break cell ties in row order."""
    n, h, w = prob.shape
    if h % grid or w % grid or pos.shape != prob.shape:
        raise ValueError("shape")
    sl = (n, grid, h // grid, grid, w // grid)
    scores = prob.reshape(sl).mean((2, 4), dtype=np.float64).reshape(n, -1)
    labels = pos.reshape(sl).sum((2, 4), dtype=np.int64).reshape(n, -1)
    which = scores.argmax(1)
    ix = np.arange(n)
    return scores[ix, which], which, labels[ix, which], (labels > 0).mean(1)


def inspection_summary(top, selpos, gt, evidence, rate=0.10):
    """At most one reviewed cell per image and a fraction of all input images in the batch."""
    n = len(gt)
    k = int(rate * n)
    if not 0 < k <= n:
        raise ValueError("insufficient images")
    idx = np.argsort(-top, kind="stable")[:k]
    hit = int(np.count_nonzero(selpos[idx]))
    blank = int(np.count_nonzero(gt[idx] == 0))
    return dict(
        k=k,
        hits=hit,
        blank=blank,
        miss_local=k - hit - blank,
        hit_fraction=hit / k,
        recall=hit / int((gt > 0).sum()),
        capture=float(selpos[idx].sum() / gt.sum()),
        random_hit=float(np.mean(evidence)),
    )
