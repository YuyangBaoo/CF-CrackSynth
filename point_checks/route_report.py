"""Replay the routing comparison and its paired lot intervals. CPU and NumPy only."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import resampling, scores
from .design import SEEDS

PANELS = ("dam", "cali", "metu")
ARMS = ("prior", "head", "all", "eight", "single", "omit", "drop", "return")
WITH_ESTIMATE = ARMS[1:2] + ARMS[3:]
METRICS = (
    "r1",
    "p1",
    "ap",
    "dice",
    "fpr",
    "precision",
    "recall",
    "within",
    "r05",
    "r2",
    "mae",
    "bias",
)
TRACK = ("r1", "mae")


def savecsv(file, rs):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rs)


def generate(folder, output=None):
    from .files import read

    data = {}
    curves = {}
    for panel in PANELS:
        base = folder / panel
        with np.load(base / "support.npz") as x:
            ids, area, y = [x[k] for k in ("lot", "eligible", "positive")]
        weights = resampling.indices(panel, ids.max() + 1)
        summary = {(r["method"], r["seed"]): r for r in read(base / "summary.json")}
        for method in ARMS:
            for s in SEEDS:
                key = panel, method, s
                info = summary[method, s]
                assert (
                    info["n"] == len(ids)
                    and info["lots"] == weights.shape[1]
                    and info["panel"] == panel
                )
                with np.load(base / f"{method}_{s}.npz") as z:
                    hist = z["hist"]
                    assert hist.sum() == area.sum() and hist[0].sum() == y.sum()
                    values = scores.summary(hist)
                    assert values["miss"] == z["actual"].sum()
                    values["within"] = z["within"].sum() / y.sum()
                    r = resampling.replay(z, weights)
                    np.testing.assert_allclose(r[0], values["r1"], atol=1e-14, rtol=0)
                    curves[key + ("r1",)] = 100 * r
                    if method in WITH_ESTIMATE:
                        error = resampling.lotmean(ids, area, z["residual"])
                        np.testing.assert_allclose(error, z["lot_error"], atol=1e-11, rtol=0)
                        values["bias"] = error.mean()
                        values["mae"] = np.abs(error).mean()
                        curves[key + ("mae",)] = resampling.estimate_mae(error, weights)
                    for k, v in values.items():
                        np.testing.assert_allclose(info[k], v, atol=1e-12, rtol=0)
                    data[key] = values
    tab = []
    compare = []
    for panel in PANELS + ("equal",):
        chosen = PANELS if panel == "equal" else [panel]
        for seed in ("mean",) + SEEDS:
            states = SEEDS if seed == "mean" else [seed]

            def pairs(method):
                return [(p, method, s) for p in chosen for s in states]

            for arm in ARMS:
                v = dict(panel=panel, seed=seed, method=arm)
                for k in METRICS:
                    v[k] = (
                        float(np.mean([data[t][k] for t in pairs(arm)]))
                        if k in data[pairs(arm)[0]]
                        else ""
                    )
                tab.append(v)
            for key in TRACK:
                use = ARMS if key == "r1" else WITH_ESTIMATE
                averages = {
                    m: np.mean([curves[p + (key,)] for p in pairs(m)], axis=0) for m in use
                }
                current = averages["return"]
                for m in use:
                    if m == "return":
                        continue
                    v = averages[m]
                    delta = current - v if key == "r1" else v - current
                    e, l, h = resampling.interval(delta, 0.95)
                    result = dict(
                        panel=panel,
                        seed=seed,
                        metric=key,
                        comparator=m,
                        proposed=float(current[0]),
                        baseline=float(v[0]),
                        advantage=e,
                        low95=l,
                        high95=h,
                    )
                    compare.append(result)
                    if panel == "equal" and seed == "mean":
                        print(
                            f"{key:4} return vs {m:7} {current[0]:.5f} {v[0]:.5f} benefit {e:+.5f} [{l:+.5f}, {h:+.5f}]"
                        )
    if output is not None:
        savecsv(output / "routing_summary.csv", tab)
        savecsv(output / "routing_contrasts.csv", compare)
    return tab, compare


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--reports", type=Path)
    opt = p.parse_args()
    generate(opt.folder, opt.reports)
