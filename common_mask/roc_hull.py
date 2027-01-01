"""ROC envelope comparison using the v1.1 numerical kernel."""
import json
from pathlib import Path
import argparse
import numpy as np
from compare import NEW, FINAL, HISTORICAL
from bisect import bisect_left


def chain(hist):
    t, f = hist.astype("i8").cumsum(1)
    x = np.r_[0, f]
    y = np.r_[0, t]
    k = np.r_[0, 1 + np.flatnonzero(x[1:] != x[:-1])]
    ix = np.r_[k[1:] - 1, len(x) - 1]
    return x[k], y[k], y[ix]


def upper_arrays(x, hi):
    # Take the upper monotone convex hull. Products use Python integers.
    a = []
    b = []
    for u, v in zip(x.tolist(), hi.tolist()):
        while len(a) >= 2 and (b[-1] - b[-2]) * (u - a[-1]) <= (v - b[-1]) * (a[-1] - a[-2]):
            a.pop()
            b.pop()
        a.append(u)
        b.append(v)
    a, b = np.array(a), np.array(b)
    assert np.all(np.interp(x, a, b) + 1.0e-5 >= hi)
    if len(a) > 1:
        assert np.all(np.diff(a) > 0) and np.all(np.diff(b) >= 0)
        assert np.all(np.diff(np.diff(b) / np.diff(a)) < 1.0e-12)
    return a, b


def hull(hist):
    x, _lo, hi = chain(hist)
    return upper_arrays(x, hi)


def inverse(H, y):
    x, t = H
    k = bisect_left(t, y)
    if k == 0:
        return 0.0
    return x[k - 1] + (y - t[k - 1]) / (t[k] - t[k - 1]) * (x[k] - x[k - 1])


def empirical(cur, rate, low=False):
    x, lo, hi = cur
    u = np.asarray(rate) * x[-1] / 100.0
    j = np.searchsorted(x, u, side="left")
    j = np.minimum(j, len(x) - 1)
    # Interpolate from the top of a vertical segment to the bottom of the next one.
    i = np.maximum(0, j - 1)
    z = hi[i] + (lo[j] - hi[i]) * (u - x[i]) / np.maximum(1, x[j] - x[i])
    y = np.where(np.abs(u - x[j]) < 1.0e-6, (lo if low else hi)[j], z)
    return y * 100.0 / hi[-1]


def envelope(H, rate):
    x, y = H
    return np.interp(np.asarray(rate) * x[-1] / 100.0, x, y) * 100.0 / y[-1]


def gaps(h, c):
    # Min, max, and the left and right values at every break in this range
    x, _lo, hi = c
    u, v = h
    assert x[-1] == u[-1] and hi[-1] == v[-1]
    xx = np.union1d(x, u)
    # Convert integer count locations only after set operations.
    xx = xx[(xx * 200 >= x[-1]) & (xx * 50 <= x[-1])]
    r = np.unique(np.r_[0.5, xx * 100.0 / x[-1], 2.0])
    a = empirical(c, r) - envelope(h, r)
    b = empirical(c, r, True) - envelope(h, r)
    b[0] = a[0]
    assert np.all(a + 1.0e-5 >= b)
    return r, a, b


def mix(z):
    # Aggregate exact functions using the union of their breakpoints.
    rr = np.unique(np.concatenate([s[0] for s in z]))
    va = []
    vb = []
    for x, hi, lo in z:
        j = np.searchsorted(x, rr)
        i = np.maximum(0, j - 1)
        v = hi[i] + (lo[j] - hi[i]) * (rr - x[i]) / np.maximum(1.0e-18, x[j] - x[i])
        va.append(np.where(x[j] == rr, hi[j], v))
        vb.append(np.where(x[j] == rr, lo[j], v))
    return rr, np.mean(va, 0), np.mean(vb, 0)


def minimum(r, hi, lo):
    w = int(np.argmin(lo))
    return float(lo[w]), float(r[w]), "left_limit" if lo[w] < hi[w] - 1.0e-7 else "attained"



def summarise(curves):
    combined = mix(curves)
    m = minimum(*combined)
    return dict(fits_draws=len(curves),low=m[0],where=m[1],kind=m[2],
                positive=sum(1 for c in curves if minimum(*c)[0]>0),
                min_individual=min(minimum(*c)[0] for c in curves),
                at_1=float(np.interp(1,combined[0],combined[1])))


def run(a):
    groups = {}
    stats = {}
    for k in (HISTORICAL if a.historical else NEW):
        values = []
        for d in range(1 if k in HISTORICAL else 3):
            with np.load(a.path/f"{k}{d}.npz") as z:
                h = z["hist"].sum(0)
            for decoder,update in h:
                values.append(gaps(hull(decoder),chain(update)))
        groups[k] = values
        stats[k] = summarise(values)
    for key,panels in ([("earlier",HISTORICAL)] if a.historical else [("primary",FINAL),("all",NEW)]):
        stats[key] = summarise(sum([groups[k] for k in panels],[]))
        print(key,stats[key])
    a.output.write_text(json.dumps(stats,allow_nan=False,indent=1)+"\n",encoding="utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--historical",action="store_true")
    run(p.parse_args())
