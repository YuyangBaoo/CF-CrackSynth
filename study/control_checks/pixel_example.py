"""Recalculate signs on the recorded Figure 2 pair from the public numerical grids.
Two-sided differences perturb only the marked logit, holding all others fixed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

ROW, COL = 122, 135


def loss(z, core, mode):
    p = expit(z)
    u = ~core.any(0)

    def avg(a, mask):
        return a[mask].sum() / max(mask.sum(), 1)

    def r(a, y, extra):
        hit = a[y].sum()
        miss = (1 - a[y]).sum()
        return 1 - (hit + 1.0e-6) / (hit + 0.27 * extra + 0.73 * miss + 1.0e-6)

    logp = -np.logaddexp(0, -z)
    logn = -np.logaddexp(0, z)
    if mode == "Direct":
        return float(
            sum(
                -np.where(y, 1.15 * lp, ln).mean() + r(t, y, t[~y].sum())
                for t, y, lp, ln in zip(p, core, logp, logn)
            )
        )
    if mode == "Paired":
        logterm = -avg(np.logaddexp(logp.sum(0), logn.sum(0)), u)
        other = p[::-1]
    else:
        assert mode == "Confidence"
        logterm = -0.5 * sum(avg(np.logaddexp(2 * lp, 2 * ln), u) for lp, ln in zip(logp, logn))
        other = p
    return float(
        logterm
        + sum(
            r(t, y, (t * (1 - j))[u].sum()) - 0.01 * avg(l, y)
            for t, j, y, l in zip(p, other, core, logp)
        )
    )


def audit(path):
    with np.load(path, allow_pickle=False) as f:
        assert int(f["slots"][f["overlaps"].argmax()]) == 371
        a = f["known"].astype(bool)
        z = f["responses"].astype(np.float64)
    assert a.shape == z.shape == (2, 256, 256)
    u = ~a.any(0)
    assert u[ROW, COL]
    scores = expit(z)
    k = []
    for p, q, y in zip(scores, scores[::-1], a):
        t = p[y].sum()
        denominator = t + 0.27 * (p * (1 - q))[u].sum() + 0.73 * (1 - p[y]).sum() + 1.0e-6
        k.append(float(0.27 * u.sum() * (t + 1.0e-6) / denominator**2))
    p, q = scores[:, ROW, COL]
    s = p * q + (1 - p) * (1 - q)
    th = (1 + k[0] * s) / (2 + sum(k) * s)
    assert q < th and p > 1 - th
    result = dict(
        row_zero_based=ROW,
        column_zero_based=COL,
        p=p,
        q=q,
        k_A=k[0],
        k_B=k[1],
        theta_A=th,
        theta_B=1 - th,
    )
    for method, expected in (("Direct", [-1, -1]), ("Confidence", [1, -1]), ("Paired", [-1, 1])):
        grad = []
        for h in [1e-3, 1e-4]:
            direction = []
            for j in range(2):
                pert = np.zeros_like(z)
                pert[j, ROW, COL] = h
                direction.append((loss(z - pert, a, method) - loss(z + pert, a, method)) / (2 * h))
            grad.append(direction)
            assert np.array_equal(np.sign(direction), expected)
        np.testing.assert_allclose(grad[0], grad[1], rtol=5.0e-5, atol=1.0e-10)
        result[method] = dict(descent_signs=expected, negative_logit_gradient=grad[-1])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    obj = audit(args.study / "plates/data/carrier_maps.npz")
    txt = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
        (args.out / "pixel.json").write_text(txt, encoding="utf8")
    print(txt.strip())
