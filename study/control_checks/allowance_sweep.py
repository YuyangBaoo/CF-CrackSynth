"""Can the same paired fit exceed both controls anywhere at FPR 0.5% to 1%?
Post hoc check on already queried prefixes. Use the original fractional ties.
No new label requests, training or threshold selection. See test_sweep.py.
"""

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from contrast_check import AUDIT, read_archive, rows, write_csv

# Budgets z = 200 * (number of allowed false positives), stored as integers.
# For the full count B the interval is [B,2B]. For L <= B <= H it is inside [L,2H].
# Slacks below are in units of hits, not proportions.
SAFE = 1e-5


def evaluate(curve, z, side="right"):
    x, y = curve
    # Right limit at an integer includes all further positives at zero additional cost.
    j = np.searchsorted(x, z, side=side)
    assert (j >= 1).all() and (j < len(x)).all()
    low = x[j - 1]
    mass = x[j] - low
    assert (mass > 0).all()
    return y[j - 1] + ((z - low) / mass) * (y[j] - y[j - 1])


def endpoints(curves, z, side):
    p, d, c = (evaluate(t, z, side) for t in curves)
    return p - d, p - c


def compare(curves, left, right):
    assert 0 < left < right
    for x, y in curves:
        assert x[0] == y[0] == 0 and right < x[-1] and y[-1] < 2**31
        assert (np.diff(x) >= 0).all() and (np.diff(y) >= 0).all()
    # No integer-grid approximation. Keep every distinct actual score-level breakpoint.
    grid = np.unique(
        np.concatenate(([left, right], *[x[(left < x) & (x < right)] for x, y in curves]))
    )
    assert grid[0] == left and grid[-1] == right
    d0, c0 = endpoints(curves, grid, "right")
    d1, c1 = endpoints(curves, grid[1:], "left")
    at_left = np.minimum(d0, c0)
    at_right = np.minimum(d1, c1)
    pd = max(d0.max(), d1.max())
    pc = max(c0.max(), c1.max())
    best = max(at_left.max(), at_right.max())
    # At least one fixed control rules out a strict win on a whole open segment
    # whenever its larger endpoint difference is negative. This yields a separate,
    # conservative upper bound, with no division at a control crossing.
    upper = max(at_left[-1], np.minimum(np.maximum(d0[:-1], d1), np.maximum(c0[:-1], c1)).max())
    gap0 = d0[:-1] - c0[:-1]
    gap1 = d1 - c1
    crossing = (gap0 * gap1) < 0
    if crossing.any():
        a = gap0[crossing]
        t = a / (a - gap1[crossing])
        da = (1 - t) * d0[:-1][crossing] + t * d1[crossing]
        ca = (1 - t) * c0[:-1][crossing] + t * c1[crossing]
        assert np.max(np.abs(da - ca)) < SAFE
        best = max(best, np.minimum(da, ca).max())
    assert best <= upper + SAFE and best <= min(pd, pc) + SAFE
    # On a segment the positive part of each strict comparison is an interval.
    lo = np.zeros_like(d1)
    hi = np.ones_like(d1)
    for y0, y1 in [(d0[:-1], d1), (c0[:-1], c1)]:
        hi[(y0 <= 0) & (y1 <= 0)] = 0
        pos = (y0 <= 0) & (y1 > 0)
        lo[pos] = np.maximum(lo[pos], y0[pos] / (y0[pos] - y1[pos]))
        neg = (y0 > 0) & (y1 <= 0)
        hi[neg] = np.minimum(hi[neg], y0[neg] / (y0[neg] - y1[neg]))
    share = (np.diff(grid) * np.maximum(hi - lo, 0.0)).sum() / (right - left)
    return dict(
        intervals=int(len(grid) - 1),
        PD=float(pd),
        PC=float(pc),
        best=float(best),
        upper=float(upper),
        start=float(at_left[0]),
        end=float(at_left[-1]),
        share=float(share),
        crossings=int(crossing.sum()),
    )


def survey(study, archive, panel, limit=15):
    from probe_stability import ensure, expand

    data = [
        v
        for v in rows(study / "audit_results/checked/full.csv")
        if v["panel"] == panel and v["test"] in ("direct", "confidence")
    ]
    (n,) = {int(v["valid"]) for v in data}
    (g,) = {int(v["positives"]) for v in data}
    b = n - g
    table = []
    for fit in sorted({v["match"] for v in data})[:limit]:
        base = f"sealed/{panel}/{fit}/"
        record = json.loads(archive.read(base + "result.json"))
        docs = record["comparisons"]
        d, c = (docs[k] for k in ("direct", "confidence"))
        assert d["first"] == c["first"] == fit + "_union"
        assert d["probe"] == c["probe"]
        curves = []
        for k in (d["first"], d["second"], c["second"]):
            payload = archive.read(base + k + ".npz")
            assert hashlib.sha256(payload).hexdigest() == record["records"][k]["curve"]
            cv = expand(BytesIO(payload))
            ensure(cv, n)
            curves.append((cv.n.astype("i8") * 200, cv.p.astype("i8")))
        lo = max(t["bounds"]["shared"]["negative_min"] for t in [d, c])
        hi = min(t["bounds"]["shared"]["negative_max"] for t in [d, c])
        # The restricted calculation uses only the two published count intervals and prefixes.
        restricted = compare(curves, lo, 2 * hi)
        # Full count used only for the separate, retrospective evaluation.
        assert 0 < lo <= b <= hi < n
        full = compare(curves, b, 2 * b)
        cuts = endpoints(curves, np.array([b, 2 * b]), "right")
        for name, deltas in zip(["direct", "confidence"], cuts):
            (v,) = [u for u in data if u["match"] == fit and u["test"] == name]
            assert abs(100 * deltas[1] / g - float(v["delta"])) < 1e-8
        assert full["best"] <= restricted["best"] + SAFE
        assert 0 <= full["share"] <= 1
        # All results in this release are separated from zero. Fail on ambiguous cases.
        # For an exclusion the extra conservative check must also succeed.
        for obj in [restricted, full]:
            assert obj["best"] > SAFE or obj["upper"] < -SAFE, (panel, fit, obj)
        row = dict(
            panel=panel,
            match=fit,
            source=v["source"],
            seed=v["seed"],
            lo=lo,
            hi=hi,
            negatives=b,
            positives=g,
            restricted_intervals=restricted["intervals"],
            restricted_upper_hits=restricted["upper"],
            restricted_sup_hits=restricted["best"],
            excluded=int(restricted["upper"] < -SAFE),
            full_intervals=full["intervals"],
            full_crossings=full["crossings"],
            PD_sup_pp=100 * full["PD"] / g,
            PC_sup_pp=100 * full["PC"] / g,
            joint_sup_pp=100 * full["best"] / g,
            joint_half_pp=100 * full["start"] / g,
            joint_one_pp=100 * full["end"] / g,
            winning_fraction=full["share"],
        )
        table.append(row)
        print(
            panel,
            fit,
            "cert",
            row["excluded"],
            "best pp",
            round(row["joint_sup_pp"], 5),
            "fraction",
            round(full["share"], 5),
            "total knots",
            full["intervals"] + 1,
            flush=True,
        )
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    root = args.study.resolve()
    sys.path.insert(0, str(root))
    table = []
    with read_archive(root, args.archives / "restricted15.zip") as z:
        for panel in AUDIT:
            table += survey(root, z, panel, 1 if args.pilot else 15)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out, "allowance" + ("_pilot" if args.pilot else ""), table)


if __name__ == "__main__":
    main()
