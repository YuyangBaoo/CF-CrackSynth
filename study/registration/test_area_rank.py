"""Compare two-stage exact recall with explicitly expanded native arrays and full sorts."""

import numpy as np, json
import native_scores as ns
import area_rank as ar


def exact(raw, p, t):
    a = raw.ravel()
    o = np.argsort(-a, kind="stable")
    g = p.ravel().astype(np.int64)
    b = t.ravel().astype(np.int64) - g
    a = a[o]
    g = g[o]
    b = b[o]
    ends = np.r_[np.nonzero(a[1:] != a[:-1])[0], len(a) - 1]
    ps = g.cumsum()[ends]
    ns0 = b.cumsum()[ends]
    P = int(ps[-1])
    N = int(ns0[-1])
    if not P or not N:
        return None, None
    ap = (np.diff(ps, prepend=0) * ps.astype(np.float64) / np.maximum(1, ps + ns0)).sum() / P
    row = {}
    for frac in [0.005, 0.01, 0.02]:
        z = np.flatnonzero(ns0 > frac * N)[0]
        p0 = ps[z - 1] if z else 0
        n0 = ns0[z - 1] if z else 0
        alpha = (N * frac - n0) / (ns0[z] - n0)
        row[str(frac)] = (p0 + (ps[z] - p0) * alpha) / P
    return row, ap


def run():
    rng = np.random.default_rng(20261230)
    calls = 0
    ties = 0
    worst = 0
    miss = 0
    for trial in range(32):
        n = int(rng.integers(4, 16))
        sl = (n, 11, 11)
        y = rng.normal(0, 1, sl)
        r = [
            y,
            y * 0.0001,
            np.zeros(sl),
            np.round(y * 3),
            y * 120,
            np.sign(y),
            np.round(y, 4) * 0.0002,
            np.rint(y + 67),
        ][trial % 8].astype("f")
        g = []
        t = []
        for j in range(n):
            hh, ww = rng.integers(2, 50, size=2)
            u = rng.random((hh, ww)) < (0.08 if trial % 2 == 0 else 0.6)
            if trial == 0 and j > 0:
                u[:] = False
            g.append(ns.encode_mask(u, 11))
            t.append(ns.area(hh, ww, 11))
            if trial < 4:
                xx = r[j][ns.owners(hh, 11)[:, None], ns.owners(ww, 11)[None, :]]
                p0, a0 = exact(xx, u, np.ones_like(u))
                p1, a1 = exact(r[j], g[-1], t[-1])
                if p0 is not None:
                    assert p0 == p1 and abs(a0 - a1) < 1e-12
        p = np.stack(g)
        t = np.stack(t)
        if trial in (25, 26, 31):
            p = p.astype(np.int64) * 2000000
            t = t * 2000000
        parents = [f"p{i // 2}" for i in range(n)]
        a, b = ar.evaluate(r, p, t, parents, draws=71, seed=1917)
        cols, num = ar.groups(parents)
        w = ar.weights(num, 71, 1917)
        for j, m in enumerate(w):
            wt = m[cols, None, None]
            z, ap = exact(r, p * wt, t * wt)
            if z is None:
                assert not np.isfinite(b[j])
                miss += 1
                continue
            worst = max(worst, abs(b[j] - z["0.01"]))
            assert abs(b[j] - z["0.01"]) < 1e-12, (j, b[j], z)
            calls += 1
            if j == 0:
                assert a["ap"]["lower"] - 1e-12 <= ap <= a["ap"]["upper"] + 1e-12
                assert a["ap"]["lower"] - 1e-12 <= a["ap"]["ap16"] <= a["ap"]["upper"] + 1e-12
                for k, v in z.items():
                    q = a["cuts"][k]
                    assert abs(q["r"] - v) < 1e-12
                    strict = r > q["logit"]
                    assert (strict * p).sum() == q["tp"] and (strict * (t - p)).sum() == q["fp"]
                    assert ((r == q["logit"]) * p).sum() == q["tied_p"]
                    assert ((r == q["logit"]) * (t - p)).sum() == q["tied_n"]
                    if (r == q["logit"]).sum() > 1:
                        ties += 1
    return dict(finite=calls, undefined=miss, with_ties=ties, max_delta=float(worst))


if __name__ == "__main__":
    print(json.dumps(run()))
