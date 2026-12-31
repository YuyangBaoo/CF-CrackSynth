"""Recompute pooled statistics with the uncertain-registration pairs included.

The additional photographs enter the previously assigned lots. Histogram
addition precedes interpolation. Audit contributions are added within lots
before taking absolute values. Report this separately from the primary answer.
"""

import argparse
from pathlib import Path

import numpy as np

from .evaluation import prefix, tasks
from .files import read, verify
from .scores import combine, summary
from .summarize import check_stats, label_name, report_errors, write
from .tabulate import stats


def concatenate(folders, file, items):
    banks = []
    for folder in folders:
        with np.load(folder / file) as a:
            banks.append({k: a[k] for k in items})
    return {k: np.concatenate([a[k] for a in banks]) for k in items}


def build(root, geometry=True):
    folders = [root / key / "dense" for key in ["survey", "resolution"]]
    out = root / "reports"
    idx = concatenate(folders, "ids.npz", ("uid", "lot", "eligible", "positive"))
    assert len(set(idx["uid"])) == len(idx["uid"]) == 503
    assert np.all(np.bincount(idx["lot"]) > 0)
    rows = []
    audits = []
    masks = []
    for task in tasks("dense", True):
        panels = [folder / "measures" / prefix(task) for folder in folders]
        info = [read(folder / "summary.json") for folder in panels]
        for method in task[3]:
            key = label_name(task, method, "dense")
            h = np.zeros((2, 65536), dtype=np.int64)
            change = []
            values = []
            for folder, record in zip(panels, info, strict=True):
                file = folder / (method + ".npz")
                verify(file, record[method]["sha"])
                with np.load(file) as z:
                    x = z["movement"].astype(np.int64)
                    check_stats(record[method]["all"], z["hist"], x)
                    h += z["hist"]
                    change.append(x)
                    if "miss" in z:
                        values.append(
                            {k: z[k] for k in ("miss", "gain", "audit", "audit_headers")}
                        )
            pooled = np.concatenate(change)
            metrics = summary(h)
            check_stats(metrics, h, pooled)
            rows.append(dict(**key, **metrics, **stats(pooled)))
            if values:
                np.testing.assert_array_equal(
                    values[0]["audit_headers"], values[1]["audit_headers"]
                )
                joined = {
                    k: np.concatenate([a[k] for a in values]) for k in ("miss", "gain", "audit")
                }
                joined["audit_headers"] = values[0]["audit_headers"]
                np.testing.assert_array_equal(joined["miss"], pooled[:, 0, :2].sum(1))
                for d in report_errors(idx["eligible"], idx["lot"], joined):
                    audits.append(dict(**key, **d))
    write(out / "merged_maps.csv", rows)
    write(out / "merged_estimates.csv", audits)
    if geometry:
        with np.load(folders[0] / "spatial.npz") as full:
            keys = full.files
        joined = concatenate(folders, "spatial.npz", keys)
        for k, counts in joined.items():
            m, s = k.rsplit("_", 1) if k != "prior" else ("prior", "-1")
            masks.append(dict(panel="dense", method=m, seed=int(s), **combine(counts)))
        write(out / "merged_geometry.csv", masks)
        masks = []
        for k, counts in concatenate(folders, "spatial_far.npz", keys).items():
            m, s = k.rsplit("_", 1) if k != "prior" else ("prior", "-1")
            masks.append(dict(panel="dense", method=m, seed=int(s), **combine(counts)))
        write(out / "merged_geometry_far.csv", masks)
    print(
        "Merged registration sensitivity",
        len(rows),
        len(audits),
        len(idx["uid"]),
        "photographs",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("statistics", type=Path)
    p.add_argument("--no-spatial", action="store_true")
    args = p.parse_args()
    build(args.statistics, not args.no_spatial)
