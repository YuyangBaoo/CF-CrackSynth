"""First-draw diagnostic on three fitted segmenters. No refitting.

Reconcile every withdrawal total to its method's own sealed zero-cut map,
pool lot errors, and replay paired lot contrasts from the same saved records.
Intervals for this added analysis are descriptive.
"""

import argparse
from pathlib import Path

import numpy as np

from .design import PRIMARY, SEEDS
from .evaluation import CHUNK, FIRST
from .files import read, seq, verify
from .resampling import estimate_mae, indices, interval, lotmean
from .summarize import tables, write

METHODS = {
    "profile_unet": "main",
    "dec_direct": "decoder",
    "dec_split": "decoder",
    "late": "decoder",
    "late_half": "decoder",
    "shared": "main",
    "half": "main",
}


def gather(root, k, n, partial):
    ret = {}
    counts = 0
    for v in seq(n, CHUNK):
        path = root / k / ("%05d.json" % v.start)
        if not path.is_file() and partial:
            continue
        part = read(path)
        assert (part["start"], part["stop"]) == (v.start, v.stop)
        counts += int(part["checks"])
        assert len(part["results"]) == 2 * len(SEEDS)
        for key, y in part["results"].items():
            assert len(y["data"]) == v.stop - v.start
            ret.setdefault(key, []).extend(y["data"])
    if partial:
        return ret, counts
    assert all(len(z) == n for z in ret.values()) and counts > n
    return ret, counts


def load(folder, seed, method, records):
    p = folder / "measures" / (FIRST + f"-s{seed}-" + METHODS[method])
    path = p / (method + ".npz")
    stats = read(p / "summary.json")[method]
    verify(path, stats["sha"])
    with np.load(path, allow_pickle=False) as f:
        recall = f["lot_r1"]
        cells = f["movement"][:, 0].astype(np.int64)
        miss = cells[:, 0] + cells[:, 1]
        gain = cells[:, 2] - cells[:, 1]
        assert cells.sum() == stats["all"]["pos"] and cells[:, 2:].sum() == stats["all"]["tp"]
        if "audit" in f:
            np.testing.assert_array_equal(miss, f["miss"])
            np.testing.assert_array_equal(gain, f["gain"])
            metrics = dict(zip(f["audit_headers"], f["audit"].T, strict=True))
        else:
            rows = records[method + str(seed)]
            metrics = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    return {"miss": miss, "gain": gain}, metrics, 100.0 * recall, stats["all"]


def report(storage, root):
    arrays = {}
    rows = []
    counts = {}
    for k in PRIMARY:
        folder = root / "survey" / k
        with np.load(folder / "ids.npz") as p:
            ids = tables(p)
        area, lot = ids["eligible"], ids["lot"]
        w = indices(k, int(lot.max() + 1))
        records, counts[k] = gather(storage, k, len(area), False)
        for s in SEEDS:
            for method in METHODS:
                truth, metrics, r1, stat = load(folder, s, method, records)
                values = dict(
                    panel=k,
                    seed=s,
                    method=method,
                    checks=counts[k],
                    r1=r1[0],
                    ap=stat["ap"] * 100,
                )
                a = {"r1": r1}
                for kind, t in truth.items():
                    values[kind + "_total"] = int(t.sum())
                    values[kind + "_rate"] = t.sum() * 1.0e4 / area.sum()
                    for est in ("estimate", "plugin", "direct"):
                        name = kind + "_" + est
                        diff = metrics[name] - t
                        e = lotmean(lot, area, diff)
                        mae = estimate_mae(e, w)
                        values[name + "_mae"] = mae[0]
                        values[name + "_bias"] = e.mean()
                        values[name + "_rmse"] = np.sqrt((e**2).mean())
                        if est == "estimate":
                            a[kind + "_mae"] = mae
                rows.append(values)
                arrays[k, s, method] = a
    effects = []
    for k in [*PRIMARY, "equal"]:
        group = PRIMARY if k == "equal" else [k]
        for left, right in [
            ("shared", "profile_unet"),
            ("shared", "dec_direct"),
            ("shared", "dec_split"),
            ("dec_direct", "dec_split"),
            ("late", "dec_direct"),
            ("late", "late_half"),
            ("shared", "half"),
        ]:
            for metric in ("r1", "miss_mae", "gain_mae"):
                new, ref = [
                    np.mean([arrays[j, s, m][metric] for j in group for s in SEEDS], 0)
                    for m in (left, right)
                ]
                delta = new - ref if metric == "r1" else ref - new
                val, l, h = interval(delta, level=0.95)
                effects.append(
                    dict(
                        panel=k,
                        method=left,
                        comparator=right,
                        metric=metric,
                        value=new[0],
                        base=ref[0],
                        advantage=val,
                        lo95=l,
                        hi95=h,
                    )
                )
    write(root / "reports" / "single_deletions.csv", rows)
    write(root / "reports" / "single_comparisons.csv", effects)
    print("Checked", sum(counts.values()), "single withdrawals per method and fit", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("withdrawal", type=Path)
    p.add_argument("statistics", type=Path)
    a = p.parse_args()
    report(a.withdrawal, a.statistics)
