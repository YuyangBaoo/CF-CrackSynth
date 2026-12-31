"""Reader-friendly reports for the main endpoints and secondary checks.

Rows labeled 'equal' average the four panel estimates with equal weights. Each
panel average uses every available matched state and draw for its named method.
Rates in the input and these summaries are fractions. In contrasts.csv recall
and its paired differences use percentages and percentage points.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .design import DATASETS, PRIMARY, SEEDS
from .resampling import interval, lotmean
from .summarize import write

LABELS = {
    "maps": ("rule", "n", "method"),
    "estimates": ("rule", "n", "method", "kind", "estimator"),
    "geometry": ("method",),
    "geometry_far": ("method",),
    "within": ("method",),
    "fixed_maps": ("n", "method"),
    "fixed_estimates": ("n", "method", "kind", "estimator"),
    "teacher": ("teacher",),
    "samples": ("scheme", "n"),
}
IGNORED = {"role", "draw", "seed", "tag", "panel"}


def csv_rows(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def group(rows, keys):
    d = defaultdict(list)
    for row in rows:
        d[tuple(row[k] for k in keys)].append(row)
    return d


def mean(rows, keys):
    labels = dict(zip(keys, [rows[0][k] for k in keys]))
    numeric = set().union(*(set(r) for r in rows)) - set(keys) - IGNORED
    for key in sorted(numeric):
        vals = [r.get(key) for r in rows]
        if None in vals or "" in vals:
            continue
        labels[key] = float(np.mean(np.asarray(vals, np.float64)))
    return labels


def collate(records, names):
    out = []
    fields = ("panel",) + names
    means = []
    for key, g in group(records, fields).items():
        record = mean(g, fields)
        means.append(record)
        out.append(dict(record, entries=len(g)))
    for label, rows in group(means, names).items():
        primary = [r for r in rows if r["panel"] in PRIMARY]
        if len(primary) == len(PRIMARY):
            out.append(dict(panel="equal", **mean(primary, names)))
    return out


def samples(table):
    for r in table:
        tag = r["tag"]
        if tag.startswith("alt"):
            r.update(scheme="alternate", n="128")
        else:
            rule, n, _ = tag.split("-")
            r.update(scheme=rule, n=n)
    return table


def diagnostics(root, quick=False):
    destination = root / "reports"
    for file, keys in LABELS.items():
        if quick and file not in ("maps", "estimates", "teacher", "samples"):
            continue
        panels = (
            DATASETS
            if file in ("maps", "estimates", "samples", "geometry", "geometry_far")
            else PRIMARY
        )
        records = {
            panel: csv_rows(root / "survey" / panel / "reports" / (file + ".csv"))
            for panel in panels
        }
        rows = sum(records.values(), [])
        if file == "samples":
            rows = samples(rows)
        write(destination / ("summary_" + file + ".csv"), collate(rows, keys))
        if file in ("maps", "estimates", "geometry", "geometry_far"):
            if not file.startswith("geometry"):
                initial = [r for r in rows if r["n"] == "128" and r["draw"] == "0"]
                write(destination / ("common_" + file + ".csv"), collate(initial, keys))
            merged = csv_rows(destination / ("merged_" + file + ".csv"))
            pooled = [r for r in rows if r["panel"] != "dense"] + merged
            write(destination / ("resolution_" + file + ".csv"), collate(pooled, keys))


def error_table(path, ids, key="miss"):
    with np.load(path) as a:
        truth = a[key].astype(float)
        areas = ids["eligible"]
        lot = ids["lot"]
        keys = a["audit_headers"].tolist()
        table = {c: a["audit"][:, j] for j, c in enumerate(keys) if c.startswith(key + "_")}

        def extract(name):
            return lotmean(lot, areas, table[key + "_" + name] - truth)

        return {
            k: extract(k)
            for k in ("estimate", "direct", "plugin", "reuse", "fold")
            if key + "_" + k in table
        }


def fold_check(root):
    """Difference between fivefold and single deletion for identical delivered maps."""
    rows = []
    for n, draws in [(128, 5), (32, 3), (8, 3)]:
        for name in PRIMARY:
            folder = root / "survey" / name
            with np.load(folder / "ids.npz") as z:
                ids = {k: z[k] for k in ("lot", "eligible")}
            total = ids["lot"].max() + 1
            sets = []
            for d in range(draws):
                for s in SEEDS:
                    family = "main" if n != 8 else "eight"
                    file = folder / "measures" / f"both-{n}-{d}-s{s}-{family}" / "shared.npz"
                    vals = error_table(file, ids)
                    sets.append(
                        np.stack(
                            [vals[k] for k in ("estimate", "fold", "reuse", "direct", "plugin")]
                        )
                    )
            x = np.stack(sets)
            dif = x[:, 1] - x[:, 0]
            assert dif.shape == (draws * len(SEEDS), total)
            delta = np.abs(x[:, 1]) - np.abs(x[:, 0])
            rows.append(
                dict(
                    panel=name,
                    n=n,
                    entries=dif.size,
                    lot_count=total,
                    mae_single=np.abs(x[:, 0]).mean(),
                    mae_fold=np.abs(x[:, 1]).mean(),
                    mae_reuse=np.abs(x[:, 2]).mean(),
                    mae_direct=np.abs(x[:, 3]).mean(),
                    mae_plugin=np.abs(x[:, 4]).mean(),
                    mean_fold_minus_single=dif.mean(),
                    mean_absolute_gap=np.abs(dif).mean(),
                    median_gap=np.median(np.abs(dif)),
                    p95_gap=np.quantile(np.abs(dif), 0.95),
                    maximum_gap=np.abs(dif).max(),
                    delta_mae=delta.mean(),
                    within_one=int((np.abs(dif) <= 1).sum()),
                    closer_single=int((delta > 1.0e-9).sum()),
                    closer_fold=int((delta < -1.0e-9).sum()),
                )
            )
    write(root / "reports" / "fold_check.csv", rows)


def paired_ranking(root):
    """Secondary 95% intervals. Compare methods on the first common draw only."""
    rows = []
    main = "both-128-0"
    for protocol, methods in [
        ("automatic", ["prior", "central"]),
        ("main", ["quarter", "half", "most", "profile_unet", "distance_unet", "flipped"]),
        (
            "controls",
            [
                "image",
                "global",
                "radial",
                "bilateral",
                "distance",
                "appearance",
                "original",
                "copy",
                "disjoint",
            ],
        ),
        ("normalized", ["unit", "fixed64"]),
        ("sam", ["points", "guided"]),
    ]:
        for control in methods:
            effects = []
            for panel in PRIMARY:
                base = root / "survey" / panel / "measures"
                vals = []
                for s in SEEDS:
                    t = s if protocol not in ("automatic", "sam") else 0
                    subj = base / f"{main}-s{s}-main" / "shared.npz"
                    other = base / f"{main}-s{t}-{protocol}" / (control + ".npz")
                    with np.load(subj) as x, np.load(other) as y:
                        vals.append(100.0 * (x["lot_r1"] - y["lot_r1"]))
                effects.append(np.stack(vals))
            effects = np.stack(effects)
            for label, arr in list(zip(PRIMARY, effects)) + [
                ("equal", effects.reshape(-1, effects.shape[-1]))
            ]:
                v, lo, hi = interval(arr.mean(0), level=0.95)
                rows.append(dict(panel=label, control=control, pp=v, lo=lo, hi=hi))
    write(root / "reports" / "first_draw_diagnostics.csv", rows)


def verify_primary(root):
    directory = root / "reports"
    effect = csv_rows(directory / "contrasts.csv")
    maps = csv_rows(directory / "summary_maps.csv")
    estimates = csv_rows(directory / "summary_estimates.csv")
    merged = csv_rows(directory / "resolution_maps.csv")
    merged_est = csv_rows(directory / "resolution_estimates.csv")
    out = []

    def find(items, panel, n, method, what):
        rows = [
            r
            for r in items
            if r["method"] == method
            and r["panel"] == panel
            and r["n"] == n
            and r["rule"] == "both"
            and (what == "r1" or (r["kind"] == "miss" and r["estimator"] == "estimate"))
        ]
        assert len(rows) == 1, (panel, n, method, what)
        return float(rows[0][what]) * (100.0 if what == "r1" else 1.0)

    for row in effect:
        if row["scope"] not in PRIMARY + ("all",) or row["group"] != "lot":
            continue
        n, method, what = row["n"], row["method"], row["measure"]
        label = "equal" if row["scope"] == "all" else row["scope"]
        for cohort, items in [
            ("as-listed", maps if what == "r1" else estimates),
            ("with-41", merged if what == "r1" else merged_est),
        ]:
            if n == "8" and cohort == "with-41":
                continue
            a = find(items, label, n, "shared", what)
            b = find(items, label, n, method, what)
            gain = a - b if what == "r1" else b - a
            if cohort == "as-listed":
                np.testing.assert_allclose(
                    [a, b, gain],
                    list(map(float, (row["shared"], row["control"], row["mean"]))),
                    rtol=1.0e-10,
                    atol=1.0e-10,
                )
            out.append(
                dict(
                    panel=label,
                    n=n,
                    method=method,
                    measure=what,
                    cohort=cohort,
                    shared=a,
                    control=b,
                    effect=gain,
                )
            )
    write(directory / "sensitivity.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    diagnostics(args.root, args.quick)
    verify_primary(args.root)
    fold_check(args.root)
    paired_ranking(args.root)
    print("Panel summaries and direct replication of the contrasts passed", flush=True)
