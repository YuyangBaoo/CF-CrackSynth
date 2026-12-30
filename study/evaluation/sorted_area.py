"""Reference implementation for exact AP and the three ranking allowances.
Full, unbinned sort and one cumulative pass through tied raw scores.
The implementation has no dependency on the histogram or primary interval code.
"""

import numpy as np


def ranking(logits, positive, total, chunk=2**19):
    x = np.asarray(logits).ravel()
    y = np.asarray(positive).ravel()
    a = np.asarray(total).ravel()
    assert x.size == y.size == a.size and np.isfinite(x).all() and (y <= a).all()
    assert chunk >= 1 and a.dtype.kind in "ui" and y.dtype.kind in "ui"
    P = int(y.sum(dtype=np.int64))
    N = int(a.sum(dtype=np.int64)) - P
    assert P > 0 and N > 0
    order = np.argsort(x, kind="quicksort")[::-1]
    p = n = atp = afp = 0
    ap = 0.0
    cuts = {}
    for start in range(0, len(order), chunk):
        stop = min(start + chunk, len(order))
        idx = order[start:stop]
        pos = y[idx].astype(np.int64)
        neg = a[idx].astype(np.int64) - pos
        pt = np.cumsum(pos) + p
        nt = np.cumsum(neg) + n
        p = int(pt[-1])
        n = int(nt[-1])
        raw = x[idx]
        done = np.empty(len(idx), bool)
        done[:-1] = raw[:-1] != raw[1:]
        done[-1] = stop == len(order) or raw[-1] != x[order[stop]]
        if not done.any():
            continue
        pt = pt[done]
        nt = nt[done]
        inc = np.diff(pt, prepend=atp)
        valid = inc > 0
        ap += float(np.sum(inc[valid] * (pt[valid] / (pt[valid] + nt[valid])), dtype=np.float64))
        for b in [5, 10, 20]:
            key = str(b / 1000)
            if key in cuts or 1000 * int(nt[-1]) <= b * N:
                continue
            j = int(np.searchsorted(nt, b * N // 1000, side="right"))
            p0 = int(pt[j - 1]) if j else atp
            n0 = int(nt[j - 1]) if j else afp
            gp = int(pt[j]) - p0
            gn = int(nt[j]) - n0
            assert gn > 0
            alpha = (b * N - 1000 * n0) / (1000 * gn)
            hits = p0 + alpha * gp
            cuts[key] = dict(
                r=hits / P,
                prec=hits / (hits + b * N / 1000),
                logit=float(raw[done][j]),
                tp=p0,
                fp=n0,
                tied_p=gp,
                tied_n=gn,
                alpha=alpha,
            )
        atp = int(pt[-1])
        afp = int(nt[-1])
    assert p == atp == P and n == afp == N and len(cuts) == 3
    return ap / P, cuts


def check(x, pos, tot, ref, chunk=2**19):
    ap, cuts = ranking(x, pos, tot, chunk)
    assert ref["ap"]["lower"] - 1e-12 <= ap <= ref["ap"]["upper"] + 1e-12
    for name, point in cuts.items():
        for key, value in point.items():
            t = ref["cuts"][name][key]
            if key in ("tp", "fp", "tied_p", "tied_n", "logit"):
                assert t == value, (name, key, t, value)
            elif key in ("r", "prec"):
                assert abs(t - value) < 1e-10, (key, t, value)
            else:
                assert abs(t - value) < 1e-7
    return ap


def test():
    import area_rank as ar

    rng = np.random.default_rng(730)
    n = 0
    for mode in ("tied", "free", "flat", "clamped", "zero_mass", "heavy"):
        for j in range(9):
            shp = (3, 7, 13)
            x = rng.normal(0, 2, shp).astype(np.float32)
            if mode == "flat":
                x.fill(0)
            if mode == "tied":
                x = x.round(0)
            if mode == "clamped":
                x *= 200
            t = rng.integers(1, 50, size=shp, dtype=np.uint16)
            if mode == "zero_mass":
                t[rng.random(shp) < 0.4] = 0
            if mode == "heavy":
                t = np.broadcast_to(np.uint16(64000), shp)
            p = rng.binomial(t, 0.15).astype(np.uint16)
            ref, _ = ar.evaluate(x, p, t, parents=["a", "b", "c"], draws=0)
            expected = 0.0
            for xi in np.unique(x):
                d = x == xi
                mask = x >= xi
                denominator = float(t[mask].sum())
                if denominator:
                    expected += (
                        float(p[d].sum()) / float(p.sum()) * float(p[mask].sum()) / denominator
                    )
            for chunk in [1, 7, 32, 51, 1000]:
                ap = check(x, p, t, ref, chunk)
                assert abs(ap - expected) < 2e-12
                n += 1
    print("Exact raw AP and cut checks", n)


if __name__ == "__main__":
    test()
