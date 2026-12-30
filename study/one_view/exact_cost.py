"""The role of the two separate denominators. Numeric checks use training data only.
Pass order_costs and a new JSON output path to summarize the existing fixed-marginal audit.
Running without arguments verifies the identities without opening any research data.
"""

from pathlib import Path
import numpy as np
import json, sys
from one_identity import load, save


def quadratic(p, q, t, h):
    # U is the last dimension. In this identity, inputs t and h are hits and misses over the core.
    a = t + 1e-6
    b = a + 0.73 * h
    c = np.sum(p * (1 - q), -1)
    u = np.sum(p * (1 - p), -1)
    cross = b + 0.27 * c
    own = b + 0.27 * u
    contrast = (1 - a / cross) - (1 - a / own)
    weight = 0.27 * a / (cross * own)
    assert np.allclose(contrast, weight * np.sum(p * (p - q), -1), atol=7e-16, rtol=1e-13)
    return contrast, weight


def residual(p, q, t1, t2, h1, h2):
    f, u = quadratic(p, q, t1, h1)
    g, v = quadratic(q, p, t2, h2)
    symmetric = 0.5 * (u + v) * np.sum((p - q) ** 2, -1)
    skew = 0.5 * (u - v) * np.sum((p - q) * (p + q), -1)

    # stable disagreement from the Bernoulli affinity
    def same(x, y):
        return x * y + (1 - x) * (1 - y)

    angle = (0.5 * np.log(same(p, p)) + 0.5 * np.log(same(q, q)) - np.log(same(p, q))).mean(-1)
    gap = f + g + angle
    err = abs(symmetric + skew + angle - gap).max()
    assert err < 4e-15 and angle.min() > -2e-15
    return gap, symmetric, skew, angle, err


def check():
    # Both views have the same one-site core and one unmarked site. The log losses on the core cancel.
    p, q = np.array([0.8]), np.array([0.75])
    left = residual(p, q, 0.02, 0.8, 0.98, 0.2)
    right = residual(p, q, 0.8, 0.02, 0.2, 0.98)
    d = dict(tiny={})
    assert left[0] < 0 < right[0]
    for name, values in [("A", left), ("B", right)]:
        d["tiny"][name] = dict(
            zip(["full", "squared", "interaction", "angular", "error"], map(float, values))
        )
    gen = np.random.default_rng(51059)
    err = 0
    count = 0
    for k in [1, 2, 3, 16, 129, 513]:
        for _ in range(8):
            p = gen.uniform(1e-5, 1 - 1e-5, (512, k))
            q = gen.uniform(1e-5, 1 - 1e-5, p.shape)
            n1, n2 = gen.integers(1, 600, size=(2, len(p)))
            t1, t2 = (n1, n2) * gen.random((2, len(p)))
            _, _, _, _, e = residual(p, q, t1, t2, n1 - t1, n2 - t2)
            err = max(err, e)
            count += len(p)
    d.update(identities=count, max_error=float(err))
    return d


def reports(folder, dest):
    d = check()
    book = load("models.json")["common"]
    supplemental = load("scoring.json")["mechanism"]["models"]
    summaries = {}
    for arm in ["union", "direct", "union_shuffle", "union_self"]:
        records = []
        for i in range(5):
            for j in range(3):
                key = f"{i}_{j}_{arm}"
                v = load(Path(folder) / (key + ".json"))
                ref = (supplemental if arm == "union_self" else book)[key]
                assert ref["tensor"] == v["state"] and ref["record"] == v["record"]
                assert v["columns"][:6] == [
                    "minimum",
                    "registered",
                    "maximum",
                    "confidence_control",
                    "confidence_log",
                    "log_cosine",
                ]
                assert v["batches"] == len(v["rows"]) == 100 and v["id"] == key
                records.extend(v["rows"])
        a = np.array(records)
        assert a.shape == (1500, 10)
        lo, mid, hi, control, collision, angular = a[:, :6].T
        assert (lo <= mid + 1e-11).all() and (mid <= hi + 1e-11).all()
        assert (angular >= -1e-11).all()
        summaries[arm] = dict(
            batches=len(a),
            pairs=8 * len(a),
            means=dict(zip(v["columns"], a.mean(0).tolist())),
            registered_below_control=int((mid < control - 1e-10).sum()),
            minimum_below_control=int((lo < control - 1e-10).sum()),
            contrast_ratio_negative=int((mid - control - angular < -1e-10).sum()),
            registered_gap=(np.quantile(mid - control, [0, 0.025, 0.5, 0.975, 1])).tolist(),
            minimum_gap=(np.quantile(lo - control, [0, 0.025, 0.5, 0.975, 1])).tolist(),
        )
        print(
            arm, summaries[arm]["registered_below_control"], summaries[arm]["minimum_below_control"]
        )
    save(dest, dict(software=d, measured=summaries))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(check())
    else:
        reports(*sys.argv[1:])
