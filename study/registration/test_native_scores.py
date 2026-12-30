"""Small fully enumerated and boundary checks for native-area and fixed-budget metrics."""

import itertools, json, sys
from pathlib import Path
import numpy as np
import native_scores as ns


def brute(y, s, f=0.01):
    y = np.asarray(y, bool).ravel()
    s = np.asarray(s).ravel()
    nf = (~y).sum() * f
    n = tp = 0
    r = None
    ap = 0.0
    for k in sorted(set(s), reverse=True):
        hits = s == k
        adds = int(y[hits].sum())
        fs = int(hits.sum() - adds)
        if r is None and n + fs > nf:
            r = (tp + adds * (nf - n) / fs) / y.sum()
        n += fs
        tp += adds
        ap += adds / y.sum() * tp / (n + tp)
    return r, ap


def test():
    rng = np.random.default_rng(434)
    m = 0.0
    calls = 0
    for steps in (1, 3, 16, 256):
        data = []
        gs = []
        N = 7
        for h, w in [(4, 6), (7, 7), (50, 22), (52, 19), (39, 17), (3, 73), (19, 20)]:
            y = rng.random((h, w)) > 0.79
            idx = rng.choice([0, 1100, 1771, 48878, 61001, 65535], size=(steps, steps)).astype(
                np.uint16
            )
            counts = ns.encode_mask(y, steps)
            total = ns.area(h, w, steps)
            weight = ns.hist(idx, counts, total)
            grid = idx[
                np.floor((np.arange(h) + 0.5) * steps / h).astype(int)[:, None],
                np.floor((np.arange(w) + 0.5) * steps / w).astype(int)[None, :],
            ]
            data.append((y.ravel(), grid.ravel()))
            gs.append(weight)
        pool = ns.roc(sum(gs))
        for b in [0.005, 0.01, 0.02]:
            yy, ss = [np.concatenate(x) for x in zip(*data)]
            v, p = brute(yy, ss, b)
            m = max(m, abs(v - pool["cuts"][str(b)]["r"]), abs(p - pool["ap"]))
            calls += 1
        w = np.random.default_rng(234).multinomial(N, np.full(N, 1 / N), size=31)
        z = ns.curves(gs, 31, 234, batch=8)
        m = max(m, abs(z[0] - pool["cuts"]["0.01"]["r"]))
        for j, adj in enumerate(w):
            y1, s1 = [
                np.concatenate(t) for t in zip(*[k for k, nn in zip(data, adj) for _ in range(nn)])
            ]
            q, _ = brute(y1, s1)
            m = max(m, abs(q - z[j + 1]))
            calls += 1
        assert m < 1.0e-11
    s = 0.0
    cases = 0
    for n in range(2, 13):
        dens = rng.uniform(0.05, 17, n)
        gifts = dens * rng.uniform(-1, 1, n)
        for r in range(min(5, n)):
            obs = ns.loss_sensitivity(gifts, dens, r)
            true = []
            for j in range(r + 1):
                for delset in itertools.combinations(range(n), j):
                    idx = [x for x in range(n) if x not in delset]
                    true.append(gifts[idx].sum() / dens[idx].sum())
            cases += len(true)
            s = max(s, abs(min(true) - obs["lower"]), abs(max(true) - obs["upper"]))
        assert s < 1.0e-10
    p = np.zeros((20, 256, 256), np.float32)
    y = np.zeros_like(p, np.uint16)
    p[0, :16, :16] = 1
    p[1, 16:32, :16] = 0.9
    p[2, :16, :16] = 0.8
    y[0, 15, 11] = 1
    y[2, 11, 11] = 1
    a, b, c, d = ns.inspection(p, y)
    o = ns.inspection_summary(a, c, y.sum((1, 2)), d)
    assert b[1] == 16 and o["hits"] == 1 and o["blank"] == 1 and o["recall"] == 0.5
    h = np.zeros((3, 2, 65536), np.uint32)
    h[:, 1, 64000] = 2**29
    h[:, 0, 43100] = 2**31
    assert np.all(ns.curves(h, 32) == 1.0)
    return dict(
        ties_and_resamples=calls,
        max_error=m,
        possible_deletions=cases,
        delete_err=s,
        selection=o,
        large_totals=True,
    )


if __name__ == "__main__":
    print(json.dumps(test()))
