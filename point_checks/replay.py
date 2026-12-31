"""Rebuild the primary contrasts from the numerical release on a CPU.

Run with NumPy and Python 3.10 or later. The archive is opened read-only.
No training software, model weights or images are used. No extraction.
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

FIRST = ("afri", "dense", "fresh", "pave")
FOLLOW = ("dam", "cali", "metu")


class Records:
    def __init__(self, path):
        self.z = ZipFile(path)
        members = self.z.namelist()
        assert len(members) == len(set(members))
        self.sums = {}
        for q in self.z.read("SHA256SUMS").decode().splitlines():
            h, k = q.split("  ", 1)
            self.sums[k] = h
        assert set(members) == set(self.sums) | {"SHA256SUMS"}

    def read(self, k):
        v = self.z.read(k)
        if sha256(v).hexdigest() != self.sums[k]:
            raise ValueError("Digest mismatch " + k)
        return v

    def get(self, k):
        return np.load(BytesIO(self.read(k + ".npz")), allow_pickle=False)

    def json(self, k):
        return json.loads(self.read(k + ".json"))


def weights(panel, g):
    n = int(g.max() + 1)
    key = ("lots-v1|" + panel + "|bootstrap").encode()
    seed = int.from_bytes(sha256(key).digest()[:16], "big")
    gen = np.random.Generator(np.random.PCG64(seed))
    a = gen.multinomial(n, np.full(n, 1 / n), size=5000)
    return np.vstack([np.ones(n, dtype=np.int64), a])


def recall(archive, w, prefix):
    """Recompute the native 1% FPR crossing from tied counts, including vertical jumps."""
    left, counts, totals = (
        archive[prefix + k].astype(np.int64) for k in ("left", "blocks", "totals")
    )
    h = archive["hist"]
    j = int(archive[prefix + "offset"])
    assert np.array_equal(h[:, :j].sum(1), left.sum(1))
    assert np.array_equal(h[:, j : j + counts.shape[2]], counts.sum(0))
    assert np.array_equal(h.sum(1), totals.sum(1))
    cv = np.concatenate([left.T[:, :, None], counts], axis=2).cumsum(2)
    pos, neg = totals @ w.T

    def batch(which, k):
        return (w * cv[:, which, k].T).sum(1)

    low = np.zeros(len(w), dtype=np.int64)
    high = low + counts.shape[2]
    assert (100 * batch(1, low) <= neg).all() and (100 * batch(1, high) > neg).all()
    while (high > low + 1).any():
        mid = (low + high) // 2
        ok = 100 * batch(1, mid) <= neg
        low[ok] = mid[ok]
        high[~ok] = mid[~ok]
    b0, b1 = batch(1, low), batch(1, high)
    p0, p1 = batch(0, low), batch(0, high)
    f = (neg / 100.0 - b0) / (b1 - b0)
    return ((1 - f) * p0 + f * p1) / pos


def errors(ids, area, residual, w):
    lot = 1e4 * np.bincount(ids, weights=residual) / np.bincount(ids, weights=area)
    return w @ np.abs(lot) / w.shape[1]


def summary(k, v, q):
    a, b = np.quantile(v[1:], [q, 1 - q])
    print(f"{k:32} {v[0]:+10.6f}  [{a:+.6f}, {b:+.6f}]")
    return [float(v[0]), float(a), float(b)]


def primary(r):
    print("Primary comparison at 128 expected checks. 97.5% paired lot intervals.")
    pooled = []
    seen = 0
    for panel in FIRST:
        root = "statistics/survey/" + panel + "/"
        with r.get(root + "ids") as info:
            ids = info["lot"]
            area = info["eligible"]
        w = weights(panel, ids)
        repeated = []
        for d in range(5):
            for s in range(3):
                name = f"both-128-{d}-s{s}-main"
                alt = "independent_replay/" + panel + "/" + name
                actions = r.json(alt)
                m = {}
                with r.get(alt) as check:
                    for i, k in enumerate(("shared", "profile_unet", "half")):
                        with r.get(root + "measures/" + name + "/" + k) as z:
                            h = z["hist"]
                            assert (
                                actions["methods"][i] == k
                                and sha256(h.tobytes()).hexdigest() == actions["histogram"][i]
                            )
                            actual = z["movement"][:, 0, :2].sum(1)
                            assert np.array_equal(actual, check["miss"][i])
                            assert actual.sum() == h[0, 32768:].sum()
                            if i <= 1:
                                x = recall(z, w, "lot_")
                                np.testing.assert_allclose(
                                    x, check["recall"][i], rtol=0, atol=1e-12
                                )
                                m[k] = 100 * x
                            if i != 1:
                                j = z["audit_headers"].tolist().index("miss_estimate")
                                y = errors(ids, area, z["audit"][:, j] - actual, w)
                                np.testing.assert_allclose(
                                    y, check["mae"][i // 2], rtol=0, atol=1e-9
                                )
                                m[k + "_mae"] = y
                            seen += 1
                repeated.append(
                    [m["shared"], m["profile_unet"], m["shared_mae"], m["half_mae"]]
                )
        vals = np.mean(repeated, axis=0)
        pooled.append(vals)
        print(
            f"{panel:8} n={len(ids):4} lots={w.shape[1]:2} R1 gain {vals[0, 0] - vals[1, 0]:+.6f} pp, error decrease {vals[3, 0] - vals[2, 0]:+.6f}"
        )
    assert seen == 180
    a, b, c, d = np.mean(pooled, axis=0)
    print(
        f"Checked {seen} native histograms. Recall (%) {b[0]:.6f} to {a[0]:.6f}. MAE {d[0]:.6f} to {c[0]:.6f}."
    )
    return {
        "recall": summary("Recall difference (pp)", a - b, 0.0125),
        "error": summary("MAE reduction per 10,000", d - c, 0.0125),
        "relative": summary("Relative MAE reduction (%)", 100 * (1 - c / d), 0.0125),
    }


def follow(r):
    print("Separate follow-up at exactly 128 checks. 95% paired lot intervals.")
    panel_values = []
    methods = ("prior", "head", "all", "eight", "single", "omit", "drop", "return")
    for p in FOLLOW:
        group = defaultdict(list)
        base = "statistics/routing/" + p + "/"
        with r.get(base + "support") as a:
            ids, area = a["lot"], a["eligible"]
        w = weights(p, ids)
        for k in methods:
            for s in range(3):
                with r.get(base + f"{k}_{s}") as z:
                    group[k].append(100 * recall(z, w, ""))
                    if k not in ("prior", "all"):
                        group[k + "_mae"].append(errors(ids, area, z["residual"], w))
        v = {k: np.mean(a, axis=0) for k, a in group.items()}
        panel_values.append(v)
        print(
            f"{p:8} n={len(ids):4} lots={w.shape[1]:2} R1 gain vs refitted ablation {v['return'][0] - v['omit'][0]:+.6f} pp"
        )
    all_v = {k: np.mean([x[k] for x in panel_values], axis=0) for k in panel_values[0]}
    result = {}
    for k in ("omit", "drop", "head", "eight", "single", "all", "prior"):
        result[k] = summary("Recall vs " + k + " (pp)", all_v["return"] - all_v[k], 0.025)
        if k + "_mae" in all_v:
            result[k + "_mae"] = summary(
                "MAE reduction vs " + k, all_v[k + "_mae"] - all_v["return_mae"], 0.025
            )
    return result


def run(path, first_only=False, verify=False):
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    a = Records(path)
    try:
        if verify:
            for k in a.sums:
                a.read(k)
            print("All member digests verified", len(a.sums))
        data = dict(primary=primary(a))
        if not first_only:
            data["followup"] = follow(a)
        return data
    finally:
        a.z.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--verify-all", action="store_true")
    p.add_argument("--save", type=Path, help="Optional new JSON file to write")
    opt = p.parse_args()
    answer = run(opt.archive, opt.primary_only, opt.verify_all)
    if opt.save:
        with opt.save.open("x", encoding="utf8") as f:
            json.dump(answer, f, indent=2)
