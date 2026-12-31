"""Exploratory review ordering on fixed already-evaluated maps.

Rank lots within a survey. Fractional lots at the spending boundary represent
expected yield from visiting a uniform fraction of the remaining native area.
"""

import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np

PRIMARY = ("afri", "dense", "fresh", "pave")
RULES = ("random", "plugin", "reuse", "fold", "direct", "estimate", "oracle")


class Inputs:
    def __init__(self, root):
        self.root = Path(root)
        self.z = zipfile.ZipFile(self.root) if self.root.is_file() else None

    def get(self, name):
        p = "statistics/survey/" + name + ".npz"
        if self.z is not None:
            return np.load(io.BytesIO(self.z.read(p)))
        return np.load(self.root / "survey" / (name + ".npz"))

    def close(self):
        if self.z is not None:
            self.z.close()


def curve(area, y, score):
    assert area.shape == score.shape == y.shape
    assert (area > 0).all() and (0 <= y).all() and (y <= area).all() and y.sum() > 0
    order = np.unique(-score / area, return_inverse=True)[1]
    x = np.r_[0, np.cumsum(np.bincount(order, area))] / area.sum()
    hits = np.r_[0, np.cumsum(np.bincount(order, y))] / y.sum()
    assert np.isclose(hits[-1], 1.0) and (np.diff(x) > 0).all()
    auc = np.dot(np.diff(x), hits[:-1] + hits[1:]) * 0.5
    return float(np.interp(0.25, x, hits)), float(auc)


def evaluate(records):
    rows = []
    for p in PRIMARY:
        with records.get(p + "/ids") as ids:
            group = ids["lot"]
            nominal = ids["eligible"]

        def totals(u):
            return np.bincount(group, weights=u)

        for d in range(5):
            draws = p + f"/both-128-{d}"
            with records.get(draws) as data:
                available = data["positive"] + data["negative"]
                np.testing.assert_array_equal(available, nominal - data["checks"])
                area = totals(available)
            for seed in range(3):
                stem = p + f"/measures/both-128-{d}-s{seed}-main/shared"
                with records.get(stem) as z:
                    y = totals(z["miss"])
                    measures = {
                        k: totals(v)
                        for k, v in zip(z["audit_headers"], z["audit"].T, strict=True)
                    }
                for key in RULES:
                    value = (
                        area
                        if key == "random"
                        else y
                        if key == "oracle"
                        else measures["miss_" + key]
                    )
                    rate, auc = curve(area, y, value)
                    rows.append(
                        dict(
                            panel=p,
                            seed=seed,
                            draw=d,
                            rule=key,
                            lots=len(area),
                            area=int(area.sum()),
                            misses=int(y.sum()),
                            quarter=rate,
                            auc=auc,
                        )
                    )
                limited = rows[-len(RULES) :]
                for m in ("quarter", "auc"):
                    assert all(x[m] <= rows[-1][m] + 1e-14 for x in limited)
                np.testing.assert_allclose(
                    [limited[0]["quarter"], limited[0]["auc"]], [0.25, 0.5]
                )
    return rows


def summarize(rows):
    assert len(rows) == 4 * 3 * 5 * len(RULES)
    out = []
    for p in PRIMARY + ("equal",):
        for k in RULES:
            data = [x for x in rows if x["rule"] == k and (p == "equal" or x["panel"] == p)]
            assert len(data) == (60 if p == "equal" else 15)
            out.append(
                dict(
                    panel=p,
                    rule=k,
                    **{m: float(np.mean([a[m] for a in data])) for m in ("quarter", "auc")},
                )
            )
    return out


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="NumericalEvidence.zip or extracted statistics directory"
    )
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    assert curve(np.array([2, 1]), np.array([2, 0]), np.array([2, 1])) == (0.25, 0.5)
    np.testing.assert_allclose(
        curve(np.array([2, 1]), np.array([2, 0]), np.array([2, 0])), [0.375, 2 / 3]
    )
    records = Inputs(args.root)
    try:
        values = evaluate(records)
    finally:
        records.close()
    tab = summarize(values)
    if args.save:
        write(args.save / "priorities.csv", tab)
        write(args.save / "priorities_all.csv", values)
    for v in tab:
        if v["panel"] == "equal":
            print(v["rule"], "quarter", round(100 * v["quarter"], 3), "AUC", round(v["auc"], 5))
