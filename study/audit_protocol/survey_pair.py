"""Paired comparison at fixed FPR with queries restricted to exposed cells.
Ranks and valid-area masses are known, the reference reader sees cell indices only.
No method fitting and no access to unqueried reference values.
"""

from pathlib import Path
from dataclasses import dataclass
import numpy as np
import csv, hashlib, json
from rank_envelope import (
    Cells,
    Curve,
    possible,
    prefix,
    join,
    bounds,
    probe_interval,
    signature,
    verdict,
    RATE,
)
from one_identity import save, load, digest


def cell_sample(mass, n, seed):
    """Sample cells proportional to their valid area without allocating an N-long CDF."""
    t = mass.reshape(-1)
    stride = 2**17
    block = np.arange(0, len(t), stride, dtype=np.int64)
    cs = np.add.reduceat(t, block, dtype=np.int64).cumsum()
    N = int(cs[-1])
    s = np.random.Generator(np.random.PCG64(seed)).integers(0, N, size=n)
    a = np.searchsorted(cs, s, side="right")
    cells = np.full(n, -1, dtype="i4")
    for k in np.unique(a):
        j = np.flatnonzero(a == k)
        start = int(block[k])
        z = t[start : start + stride].cumsum(dtype=np.int64)
        i = np.searchsorted(z, s[j] - (cs[k - 1] if k else 0), side="right")
        cells[j] = i + start
    assert np.all(cells >= 0) and np.all(t[cells] > 0)
    return cells


def get_probes(mass, read, seed, count=2048, addresses=None):
    """For a simulated cell-count survey, draw one site's label conditional on
    each revealed cell's counts. This is equivalent to a uniform valid site.
    With explicit addresses, use the actual pixel values returned by the provider.
    """
    if addresses is None:
        ids = cell_sample(mass, count, seed)
    else:
        ids = addresses["ids"]
        assert len(ids) == count and ids.dtype == np.int32
    k = np.unique(ids)
    a = mass.reshape(-1)[k]
    y = read(k)
    N = int(mass.sum(dtype=np.int64))
    seen = Cells(k, a, y)
    seen.validate(N)
    j = np.searchsorted(k, ids)
    if addresses is None:
        select = np.random.default_rng(seed + 100000).integers(0, a[j], size=count)
        individual = select < y[j]
        mode = "uniform via valid cell counts"
    else:
        individual = addresses["labels"]
        assert len(individual) == count and individual.dtype == np.bool_
        assert np.all((~individual) | (y[j] > 0)) and np.all(individual | (a[j] > y[j]))
        mode = "uniform native addresses"
    return seen, dict(
        seed=int(seed),
        draws=count,
        negative=int((~individual).sum()),
        mode=mode,
        selected=signature(ids),
        observed=signature(individual),
    )


def burden(c, N, nphotos):
    # Report tile and photograph exposure separately. No translation into labor costs.
    v = c.ids.astype(np.int64)
    z = (v // 65536) * 256 + ((v // 4096) % 16) * 16 + ((v // 16) % 16)
    neg, pos = c.counts()
    return dict(
        known_neg=neg,
        known_pos=pos,
        area=neg + pos,
        pixel_share=(neg + pos) / N,
        cells=len(v),
        cell_share=len(v) / (nphotos * 65536),
        tile16=len(np.unique(z)),
        tile16_share=len(np.unique(z)) / (nphotos * 256),
        photos=len(np.unique(v // 65536)),
    )


def compress(c, goal):
    # A pure negative run is a constant-hit interval. Store gaps in negative
    # counts and only those complete levels where some positives enter.
    dp = np.diff(c.p)
    i = np.flatnonzero(dp)
    prior = c.n[i]
    end = c.n[i + 1]
    gap = (
        np.diff(np.r_[0, prior]) - np.r_[0, end - prior][:-1] if len(i) else np.empty(0, dtype="i8")
    )
    assert (gap >= 0).all()
    with Path(goal).open("xb") as h:
        np.savez_compressed(
            h,
            gap=gap.astype("i8"),
            d=(end - prior).astype("i8"),
            p=dp[i].astype("i8"),
            last=np.array(c.n[-1], np.int64),
        )


def expand(goal):
    with np.load(goal, allow_pickle=False) as z:
        gap, d, p = z["gap"], z["d"], z["p"]
        last = int(z["last"])
    assert gap.shape == d.shape == p.shape
    assert (gap >= 0).all() and (d >= 0).all() and (p > 0).all()
    n = np.r_[0, np.column_stack([gap, d]).ravel().cumsum(), last]
    pos = np.r_[0, np.column_stack([np.zeros_like(p), p]).ravel().cumsum(), p.sum(dtype=np.int64)]
    assert (n[1:] >= n[:-1]).all()
    return Curve(n, pos)


def ensure(c, N):
    assert 0 < c.n[-1] + c.p[-1] <= N
    assert c.n[-1] > N // 100 or c.n[-1] + c.p[-1] == N


def ruled(a, b, N, known, ci=None):
    low = max(1, known["known_neg"])
    high = min(N - 1, N - known["known_pos"])
    if ci is not None:
        low = max(low, ci[0])
        high = min(high, ci[1])
    if low > high:
        return None
    return bounds(a, b, N, low, high)


def estimates(a, b, N, first, second, probe, error=0.025):
    ensure(a, N)
    ensure(b, N)
    ci = probe_interval(N, probe["negative"], probe["draws"], error)
    u = ruled(a, b, N, first)
    v = ruled(a, b, N, second)
    w = ruled(a, b, N, second, ci)
    results = dict(
        bare=u,
        charged=v,
        shared=w,
        negative_lower=ci[0],
        negative_upper=ci[1],
        label_error=error,
        tail_direction=verdict(u),
        all_known_direction=verdict(v),
        direction=verdict(w),
        separate_direction=verdict(w, "separate_"),
    )
    return results


def direct_area(t, N):
    # Apply the 1% area rule to complete score levels. All cells in the chosen
    # prefix were already disclosed by the full negative-budget audit.
    c = Curve.build(t)
    k = int(np.searchsorted(c.n + c.p, N // RATE, side="right")) - 1
    return int(c.p[k]), int(c.n[k])


def partial_rank(raw, mass, read, log, tag, save_to):
    N = int(mass.sum(dtype=np.int64))
    m = prefix(raw, mass, read)
    c = Curve.build(m)
    ensure(c, N)
    last = int(np.searchsorted(-m.scores, -m.scores[-1], side="left"))
    prev = int(m.area[:last].sum(dtype=np.int64) - m.hits[:last].sum(dtype=np.int64))
    nt, pt = m.counts()
    assert nt == c.n[-1] and pt == c.p[-1]
    ap, an = direct_area(m, N)
    summary = dict(
        **log,
        key=tag,
        N=N,
        prefix_cells=len(m.ids),
        redacted_ids=signature(m.ids),
        exposed=signature(m.hits),
        known_neg=nt,
        known_pos=pt,
        final_neg=nt - prev,
        fixed_area_hit=ap,
        fixed_area_false=an,
    )
    if save_to is not None:
        base = Path(save_to)
        base.mkdir(parents=True, exist_ok=True)
        f = base / (tag + ".npz")
        compress(c, f)
        summary["curve"] = digest(f)
        check = expand(f)
        hi = min(N - 1, N - pt)
        if nt <= hi and nt > 0:
            st = bounds(c, check, N, nt, hi)
            assert -2.01e-6 <= st["lo"] <= 0 <= st["hi"] <= 2.01e-6
        save(base / (tag + ".json"), summary)
    return m, c, summary


def compare(a, b, trial, N, nphotos, error=0.025):
    t, u, meta = a
    v, w, other = b
    probe, prob = trial
    union = join([t, v], N)
    total = join([union, probe], N)
    first = burden(union, N, nphotos)
    second = burden(total, N, nphotos)
    assert (
        first["area"]
        <= 2 * (N // 100) + meta["final_neg"] + other["final_neg"] + first["known_pos"]
    )
    band = estimates(u, w, N, first, second, prob, error)
    baseline = meta["fixed_area_hit"] - other["fixed_area_hit"]
    return dict(
        first=meta["key"],
        second=other["key"],
        N=N,
        photographs=nphotos,
        tail=first,
        with_probes=second,
        probe=prob,
        area_proxy=int(np.sign(baseline)),
        bounds=band,
    )
