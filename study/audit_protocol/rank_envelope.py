"""Which part of a reference mask is needed to compare two R1 scores?
Read a descending score prefix through the first level over one percent of
ALL valid pixels in negatives. This is an upper bound on any eligible budget.
A reference may be read only by the supplied reveal callback. Population size,
native cell masses and a score field are observable before any labels are read.
"""

from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import math
import hashlib
from pathlib import Path
import numpy as np

RATE = 100
SCALE = 1_000_000
# Positive and negative masses are integers. Upper bound for products below.
MAX_N = 8_000_000_000


def signature(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


@dataclass
class Cells:
    ids: np.ndarray
    area: np.ndarray
    hits: np.ndarray

    def validate(self, N):
        assert self.ids.ndim == self.hits.ndim == self.area.ndim == 1
        assert self.ids.shape == self.hits.shape == self.area.shape
        assert all(a.dtype.kind in "ui" for a in (self.ids, self.area, self.hits))
        assert np.all(self.ids >= 0)
        assert np.all(self.area >= self.hits) and np.all(self.area > 0)
        assert 1 <= int(self.area.sum(dtype=np.int64)) <= N <= MAX_N

    def counts(self):
        n = int(self.area.sum(dtype=np.int64))
        p = int(self.hits.sum(dtype=np.int64))
        return (n - p, p)

    def save(self, name, **extras):
        with Path(name).open("xb") as h:
            np.savez_compressed(h, ids=self.ids, area=self.area, hits=self.hits, **extras)


@dataclass
class Prefix(Cells):
    scores: np.ndarray

    def check(self, N):
        self.validate(N)
        assert self.scores.shape == self.ids.shape and self.scores.dtype.kind == "f"
        assert np.isfinite(self.scores).all()
        assert (self.scores[1:] <= self.scores[:-1]).all()
        assert len(np.unique(self.ids)) == len(self.ids)
        n, p = self.counts()
        i = int(np.searchsorted(-self.scores, -self.scores[-1], side="left"))
        assert (
            int(self.area[:i].sum(dtype=np.int64)) - int(self.hits[:i].sum(dtype=np.int64))
            <= N // RATE
        )
        assert n > N // RATE or n + p == N
        return self

    def store(self, name):
        self.save(name, scores=self.scores)


def read_prefix(path, N):
    with np.load(path, allow_pickle=False) as z:
        return Prefix(z["ids"], z["area"], z["hits"], z["scores"]).check(N)


def _top(scores, area, count):
    # The workspace is a disposable copy. The original ranking remains unaltered.
    if count == len(scores):
        ids = np.flatnonzero(area)
    else:
        level = np.partition(scores, len(scores) - count)[len(scores) - count]
        ids = np.flatnonzero((scores >= level) & (area > 0))
    if not len(ids):
        return ids.astype(np.int32)
    return ids[np.argsort(-scores[ids], kind="stable")].astype(np.int32)


def prefix(raw, mass, reveal):
    """No reference can be inspected before its candidate list is issued.
    Query only an amount whose last score level cannot be skipped, even if
    every still undecided queried site is negative. Include all ties.
    """
    scores = raw.reshape(-1)
    area = mass.reshape(-1)
    assert area.shape == scores.shape and 0 < len(area) < 2**31 and area.dtype.kind in "ui"
    assert np.isfinite(scores).all() and scores.dtype.kind == "f" and area.min() >= 0
    N = int(area.sum(dtype=np.int64))
    assert 0 < N <= MAX_N
    need = N // RATE + 1
    n = min(len(scores), max(1024, (len(scores) + 39) // 40))
    done = 0
    found = []
    while True:
        ids = _top(scores, area, n)
        if len(ids):
            u = scores[ids]
            v = area[ids]
            c = np.cumsum(v, dtype=np.int64)
            while done < len(ids):
                # The first complete score group potentially large enough.
                goal = (int(c[done - 1]) if done else 0) + need
                j = int(np.searchsorted(c, goal, side="left"))
                if j >= len(ids):
                    stop = len(ids)
                else:
                    stop = j + 1
                    if stop < len(u) and u[stop] == u[j]:
                        lo, hi = stop, len(ids)
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if u[mid] == u[j]:
                                lo = mid + 1
                            else:
                                hi = mid
                        stop = lo
                assert stop > done
                obs = reveal(ids[done:stop])
                assert obs.shape == (stop - done,) and obs.dtype.kind in "iu"
                assert (obs >= 0).all() and (obs <= v[done:stop]).all()
                found.append(np.array(obs, copy=True))
                need -= int(v[done:stop].sum(dtype=np.int64)) - int(obs.sum(dtype=np.int64))
                done = stop
                if need <= 0:
                    break
        if need <= 0 or n == len(area):
            break
        n = min(len(area), 2 * n)
    assert done > 0 and (need <= 0 or int(c[-1]) == N)
    return Prefix(ids[:done].copy(), v[:done].copy(), np.concatenate(found), u[:done].copy()).check(
        N
    )


def join(pieces, N):
    """Charge and count every revealed cell exactly once, including overlaps."""
    blocks = tuple(pieces)
    if len(blocks) == 1:
        return blocks[0]
    flat = [np.concatenate([getattr(m, k) for m in blocks]) for k in ["ids", "area", "hits"]]
    order = np.argsort(flat[0], kind="stable")
    ids, m, p = [v[order] for v in flat]
    same = ids[1:] == ids[:-1]
    for a in (m, p):
        assert np.array_equal(a[1:][same], a[:-1][same])
    keep = np.r_[True, ~same]
    out = Cells(ids[keep], m[keep], p[keep])
    out.validate(N)
    return out


def possible(c, N):
    n, p = c.counts()
    lower = max(n, 1)
    upper = min(N - p, N - 1)
    if lower > upper:
        raise ValueError("One reference class is absent.")
    return lower, upper


def probe_interval(total, negatives, draws, error=0.025):
    """One set of iid uniform native-pixel draws WITH replacement per panel.
    Conservative outward rounding of the two-sided Clopper-Pearson limits.
    This probability covers sampling only, conditional on the fixed population.
    """
    from scipy.special import betaincinv

    assert 0 <= negatives <= draws and 0 < error < 1 and draws >= 1
    k, n = int(negatives), int(draws)
    low = float(betaincinv(k, n - k + 1, error / 2)) if k else 0.0
    high = float(betaincinv(k + 1, n - k, 1 - error / 2)) if k < n else 1.0
    assert 0 <= low <= high <= 1
    return max(1, math.floor(total * low) - 1), min(total - 1, math.ceil(total * high) + 1)


@dataclass
class Curve:
    # Cumulative counts AFTER each complete tie. Include an initial zero.
    n: np.ndarray
    p: np.ndarray

    @classmethod
    def build(cls, t):
        cut = np.r_[np.flatnonzero(t.scores[:-1] != t.scores[1:]), len(t.ids) - 1]
        p = np.r_[0, t.hits.cumsum(dtype=np.int64)[cut]]
        n = np.r_[0, t.area.cumsum(dtype=np.int64)[cut]] - p
        assert np.all(n[1:] >= n[:-1]) and np.all(p[1:] >= p[:-1])
        return cls(n, p)

    def section(self, B):
        idx = np.searchsorted(self.n, B // RATE, side="right")
        assert np.all(idx < len(self.n))
        n0 = self.n[idx - 1]
        a = self.p[idx - 1]
        b = B - RATE * n0
        c = self.p[idx] - a
        d = RATE * (self.n[idx] - n0)
        assert np.all((b >= 0) & (d > b) & (c >= 0))
        return a, b, c, d

    def exact(self, B):
        a, b, c, d = [int(v) for v in self.section(int(B))]
        return Fraction(a * d + b * c, d)

    def hit_limits(self, B):
        """Lower and upper bounds in millionths of an actual foreground pixel.
        Integer arithmetic, including oversized ties, before division by N-B.
        """
        a, b, c, d = self.section(B)
        good = (b <= 2_000_000_000) & (c <= 4_000)
        # Use arbitrary precision if b*c*SCALE could exceed signed int64.
        doubtful = (~good) & (b > 0) & (c > 0)
        if doubtful.any():
            unsafe = b > ((2**63 - 1) // SCALE) // np.maximum(c, 1)
        else:
            unsafe = np.zeros_like(b, dtype=bool)
        if unsafe.any():
            q = (np.where(unsafe, 0, b) * c) * SCALE
            floor0, mod = np.divmod(q, d)
            for j in np.flatnonzero(unsafe):
                x, y = divmod(int(b[j]) * int(c[j]) * SCALE, int(d[j]))
                floor0[j] = x
                mod[j] = y
        else:
            floor0, mod = np.divmod((b * c) * SCALE, d)
        floor0 += a * SCALE
        return floor0, floor0 + (mod > 0)

    def changes(self, lo, hi):
        # A negative-only segment has constant hits. Its interior knots can be dropped.
        # Positive-only levels may give a discontinuity. Include the integer just below.
        j = max(0, int(np.searchsorted(self.n, lo // RATE, side="left")) - 1)
        k = min(len(self.n) - 1, int(np.searchsorted(self.n, hi // RATE, side="right")))
        sel = np.flatnonzero(self.p[j + 1 : k + 1] != self.p[j:k]) + j
        v = np.r_[self.n[sel], self.n[sel + 1]] * RATE
        v = v[(v > lo) & (v <= hi)]
        return np.r_[v - 1, v]


def outward(x, high):
    # SCALE*N < 2**53, so the two integer arguments are exactly representable.
    return math.nextafter(float(x), math.inf if high else -math.inf)


def bounds(a, b, N, lo, hi):
    """Sharp partial-identification endpoints, rounded outwards by less than
    2/SCALE of a foreground pixel divided by the smallest possible P, plus
    floating point conversion. Positive-only jumps use the rightmost feasible
    flag mass at a complete negative boundary (same convention as R1).
    """
    assert 1 <= lo <= hi < N <= MAX_N
    z = np.unique(np.r_[lo, hi, a.changes(lo, hi), b.changes(lo, hi)]).astype(np.int64)
    lower = np.inf
    upper = -np.inf
    for i in range(0, len(z), 200000):
        u = z[i : i + 200000]
        al, ah = a.hit_limits(u)
        bl, bh = b.hit_limits(u)
        denom = SCALE * (N - u)
        low = (al - bh) / denom
        high = (ah - bl) / denom
        il, ih = int(low.argmin()), int(high.argmax())
        if low[il] < lower:
            lower = float(low[il])
            x = int(u[il])
        if high[ih] > upper:
            upper = float(high[ih])
            y = int(u[ih])
    # Looser reference that permits two incompatible totals in one comparison.
    floor = float(a.exact(lo) / (N - lo) - b.exact(hi) / (N - hi))
    ceiling = float(a.exact(hi) / (N - hi) - b.exact(lo) / (N - lo))
    return dict(
        lo=outward(lower, False),
        hi=outward(upper, True),
        left=x,
        right=y,
        separate_lo=outward(floor, False),
        separate_hi=outward(ceiling, True),
        negative_min=int(lo),
        negative_max=int(hi),
        knots=len(z),
    )


def verdict(band, name=""):
    if band is None:
        return 0
    return int(band[name + "lo"] > 0) - int(band[name + "hi"] < 0)
