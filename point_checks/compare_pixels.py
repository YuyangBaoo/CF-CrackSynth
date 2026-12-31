"""Reconcile the direct native enumeration with the published numerical records."""

import argparse
from pathlib import Path

import numpy as np

from .design import PRIMARY
from .files import array_digest, read, verify
from .resampling import estimate_mae, indices, lotmean
from .summarize import write


def check(home, stats, partial=False):
    rows = []
    for panel in PRIMARY:
        folder = stats / "survey" / panel
        with np.load(folder / "ids.npz") as a:
            g = a["lot"]
            t = a["eligible"]
        w = indices(panel, max(g) + 1)
        for d in range(5):
            for s in range(3):
                j = f"both-128-{d}-s{s}-main"
                f = home / panel / (j + ".npz")
                b = folder / "measures" / j
                if partial and (
                    not f.with_suffix(".json").is_file() or not (b / "summary.json").is_file()
                ):
                    continue
                hd = read(f.with_suffix(".json"))
                meta = read(b / "summary.json")
                with np.load(f) as record:
                    for i, method in enumerate(("shared", "profile_unet", "half")):
                        assert hd["methods"][i] == method
                        p = b / (method + ".npz")
                        verify(p, meta[method]["sha"])
                        row = dict(
                            panel=panel,
                            draw=d,
                            seed=s,
                            method=method,
                            images=len(t),
                            pixels=hd["total"][i],
                        )
                        with np.load(p) as main:
                            h = main["hist"]
                            assert (
                                h.sum() == row["pixels"]
                                and array_digest(h) == hd["histogram"][i]
                            )
                            np.testing.assert_array_equal(
                                record["miss"][i], main["movement"][:, 0, :2].sum(1)
                            )
                            if i <= 1:
                                delta = abs(record["recall"][i] - main["lot_r1"])
                                assert delta.max() < 1.0e-12
                                row.update(max_recall_change=float(delta.max()))
                            if i in (0, 2):
                                est = main["audit"][
                                    :, main["audit_headers"].tolist().index("miss_estimate")
                                ]
                                loss = lotmean(g, t, est - main["miss"])
                                eps = abs(record["mae"][i // 2] - estimate_mae(loss, w))
                                err = abs(record["signed"][i // 2] - loss)
                                assert eps.max() < 1.0e-9 and err.max() < 1.0e-9
                                row.update(
                                    max_mae_change=float(eps.max()),
                                    max_lot_change=float(err.max()),
                                )
                        rows.append(row)
    assert len(rows) > 0
    if not partial:
        assert len(rows) == 180
        write(stats / "reports" / "native_check.csv", rows)
    print(
        "Verified",
        len(rows),
        "histograms",
        sum(x["images"] for x in rows),
        "photos with repeats",
    )
    for col in ("max_recall_change", "max_mae_change", "max_lot_change"):
        print(col, max(r[col] for r in rows if col in r))


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("home", type=Path)
    q.add_argument("statistics", type=Path)
    q.add_argument("--partial", action="store_true")
    v = q.parse_args()
    check(v.home, v.statistics, v.partial)
