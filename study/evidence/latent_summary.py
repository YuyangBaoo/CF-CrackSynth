"""Summarize the post-training audit using counts. Repeated carriers are not independent images."""

import csv, json, sys, io, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from paired_history import save, savecsv


def rows(z, path):
    with z.open(path) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))


def aggregate(z, carrier):
    files = sorted(x for x in z.namelist() if x.endswith("_" + carrier + "/teacher.csv"))
    assert len(files) == 5
    native = {}
    data = []
    for f in files:
        r = rows(z, f)
        assert len(r) == 64
        for a in r:
            assert int(a["native"]) == native.setdefault(a["carrier"], int(a["native"]))
        data += r
    assert (
        len(native) == 64
        and len(data) == len(set((r["source"], r["carrier"]) for r in data)) == 320
    )

    def tab(a):
        qty = lambda k: sum(int(r[k]) for r in a)
        lost, area, pos = qty("missed"), qty("allowed"), qty("native")
        return dict(
            grids=len(a),
            unique=len(set(t["carrier"] for t in a)),
            has_native=sum(int(t["native"]) > 0 for t in a),
            any_missed=sum(int(t["missed"]) > 0 for t in a),
            distinct_missed=len(set(t["carrier"] for t in a if int(t["missed"]))),
            positive=pos,
            negative_set=area,
            total=qty("cells"),
            missed=lost,
            missed_among_native=lost / pos if pos else None,
            native_among_screened=lost / area if area else None,
            allowed_share=area / qty("cells"),
        )

    return dict(
        pooled=tab(data),
        unique_positive=sum(j > 0 for j in native.values()),
        unique_pixels=sum(native.values()),
        source={
            name: tab([r for r in data if r["source"] == name])
            for name in sorted(set(r["source"] for r in data))
        },
        eligible=tab([r for r in data if int(r["clearance"]) >= 32]),
    )


def checks(z):
    data = []
    for f in sorted(z.namelist()):
        if not "_tutproxy/" in f or not f.endswith(".csv") or f.endswith("teacher.csv"):
            continue
        a = rows(z, f)
        assert len(a) == 800 and [int(q["step"]) for q in a] == list(range(800))
        assert len(set(q["carrier"] for q in a)) == 64
        data += a
    assert len(data) == 12000
    arrays = {
        k: np.array([float(r[k]) for r in data]) for k in data[0] if k not in ("carrier", "source")
    }
    u, h, k, m = [arrays[t] for t in ("untouched", "uncovered_native", "k", "m")]
    assert m.min() > 1 and np.all(h <= k) and np.all(k <= m)
    np.testing.assert_allclose(arrays["expected"], h + (u - 2 * h) * k / m, rtol=0, atol=1.0e-7)
    np.testing.assert_allclose(
        arrays["variance"],
        k * (m - k) * (m * u - (u - 2 * h) ** 2) / (m * m * (m - 1)),
        rtol=0,
        atol=1.0e-7,
    )
    np.testing.assert_array_equal(arrays["bound"], np.minimum(h, m - k) + np.minimum(u - h, k))
    assert (arrays["agreement_violations"] == 0).all()
    assert (arrays["direct_errors"] == 2 * h + arrays["signed_violations"]).all()
    assert (arrays["reassigned"] <= arrays["bound"]).all()
    assert (arrays["in_block"] <= arrays["bound"]).all()
    total = {
        k: float(v.sum()) if v.dtype.kind == "f" and k in ("expected", "variance") else int(v.sum())
        for k, v in arrays.items()
        if k not in ("seed", "step")
    }
    pairs = [
        ("direct_errors", "direct_den"),
        ("screened_errors", "screened_den"),
        ("screened_errors", "edge_removed_errors"),
        ("edge_removed_errors", "edge_removed_den"),
        ("agreement_violations", "untouched"),
        ("reassigned", "untouched"),
        ("in_block", "untouched"),
        ("wider_errors", "untouched"),
        ("digital_imbalance", "untouched"),
        ("invisible_core", "positive_labels"),
        ("signed_violations", "one"),
    ]
    total["pairs"] = len(data)
    total["unique"] = len(set(t["carrier"] for t in data))
    total["ratio"] = {a + "_over_" + b: total[a] / total[b] for a, b in pairs}
    total["standardized_residual"] = (total["reassigned"] - total["expected"]) / np.sqrt(
        total["variance"]
    )
    total["share_exceeding_zero"] = {
        k: float((arrays[k] > 0).mean())
        for k in ("direct_errors", "screened_errors", "reassigned", "in_block", "wider_errors")
    }
    return total


def run(archive, out):
    with zipfile.ZipFile(archive) as z:
        result = {k: aggregate(z, k) for k in ("tutproxy", "cif336")}
        result["correspondence"] = checks(z)
    save(Path(out), result)
    for tag in ("tutproxy", "cif336"):
        a = result[tag]["pooled"]
        print(tag, a["grids"], a["missed_among_native"], a["native_among_screened"])
    print("Core masks", result["correspondence"]["ratio"])


if __name__ == "__main__":
    run(*sys.argv[1:])
