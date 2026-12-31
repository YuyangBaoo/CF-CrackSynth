"""Repeat-sampling diagnostics for fixed development sets.

The eight sets are fixed. Report uncertainty from repeated draws alone.
Only the first 128 repetitions per set include all split policies.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .simulation import CODES
from .summarize import write


def matrix(rows, field, arm, limit):
    table = {
        (r["code"], int(r["draw"])): float(r[field])
        for r in rows
        if r["method"] == arm and int(r["draw"]) < limit
    }
    assert len(table) == len(CODES) * limit
    return np.array([[table[d, k] for k in range(limit)] for d in CODES])


def row(key, value, **metadata):
    return dict(
        **metadata,
        draws=value.size,
        quantity=key,
        mean=value.mean(),
        mc_se=np.sqrt(np.var(value, axis=1, ddof=1).mean() / value.size),
    )


def analyze(folder):
    with (folder / "draws.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 * (512 + 3 * 128)
    out = []
    for target in ("miss", "gain"):
        for repeats in (128, 512):
            errors = {}
            for arm in ["shared", "quarter", "half", "most"] if repeats == 128 else ["shared"]:

                def read(s):
                    return matrix(rows, target + "_" + s, arm, repeats)

                def add(method, key, x):
                    out.append(row(key, x, target=target, policy=arm, estimate=method))

                truth = read("truth")
                add("reference", "truth", truth)
                for method in ["estimate", "direct", "plugin"] + (
                    ["fold", "reuse"] if arm == "shared" else []
                ):
                    diff = read(method) - truth
                    errors[arm, method] = diff
                    for name, x in (("bias", diff), ("mae", abs(diff)), ("mse", diff**2)):
                        add(method, name, x)
                    if method in ("direct", "estimate"):
                        prefix = "direct_" if method == "direct" else ""
                        diag = read(prefix + "diag")
                        off = read(prefix + "interaction")
                        for label, val in [
                            ("diagonal", diag),
                            ("interaction", off),
                            ("second_moment", diag + off),
                            ("second_moment_error", diag + off - diff**2),
                            ("diagonal_error", diag - diff**2),
                            ("negative_second_moment", (diag + off < 0).astype(float)),
                        ]:
                            add(method, label, val)
                    if arm != "shared" or method != "estimate":
                        add(
                            method,
                            "excess_mae_vs_shared",
                            abs(diff) - abs(errors["shared", "estimate"]),
                        )
                        add(
                            method,
                            "bias_difference_vs_shared",
                            diff - errors["shared", "estimate"],
                        )
    write(folder / "simulation_checks.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    analyze(p.parse_args().folder)
