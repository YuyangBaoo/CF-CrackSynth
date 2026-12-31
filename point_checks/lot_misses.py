"""Lot misses for an observed drawing, counting every area in native pixels."""

import argparse
from pathlib import Path

import numpy as np

from .design import PRIMARY, SEEDS
from .evaluation import FIRST
from .files import read, verify
from .resampling import lotmean
from .summarize import write


def data(root):
    rows = []
    for panel in PRIMARY:
        f = root / "survey" / panel
        with np.load(f / "ids.npz") as ids:
            area, g = ids["eligible"], ids["lot"]
        for seed in SEEDS:
            d = f / "measures" / (FIRST + f"-s{seed}-main")
            spec = read(d / "summary.json")
            for m in ["shared", "half"]:
                path = d / (m + ".npz")
                verify(path, spec[m]["sha"])
                with np.load(path) as a:
                    y = a["miss"]
                    h = a["audit_headers"].tolist()
                    out = {"actual": y}
                    for name in ("estimate", "plugin", "direct", "fold", "reuse"):
                        if "miss_" + name in h:
                            out[name] = a["audit"][:, h.index("miss_" + name)]
                    per = {k: lotmean(g, area, t) for k, t in out.items()}
                    for i, minibatch in enumerate(np.bincount(g)):
                        rows.append(
                            dict(
                                panel=panel,
                                seed=seed,
                                method=m,
                                lot=i,
                                images=int(minibatch),
                                **{k: r[i] for k, r in per.items()},
                            )
                        )
    assert len(rows) == 594
    write(root / "reports" / "lot_misses.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("statistics", type=Path)
    data(p.parse_args().statistics)
