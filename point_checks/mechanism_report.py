"""Replay the post hoc factorial diagnostic. No fits or predictions are selected."""

import argparse
from pathlib import Path

import numpy as np

from . import resampling, scores
from .design import SEEDS
from .files import read
from .route_report import METRICS, PANELS, savecsv

BASE = {
    "8_omit_omit": "omit",
    "8_return_omit": "drop",
    "8_return_return": "return",
    "8_raw": "eight",
}
ROWS = (
    tuple(
        f"8_{a}_{b}" for a in ("omit", "counts", "return") for b in ("omit", "counts", "return")
    )
    + ("8_raw",)
    + tuple(f"{k}_{v}" for k in [2, 4] for v in ("raw", "omit_omit", "return_return"))
)
assert len(ROWS) == 16 and len(set(ROWS)) == 16


def report(root):
    results = {}
    ranks = {}
    for p in PANELS:
        a = root / "routing" / p
        b = root / "mechanism" / p
        with np.load(a / "support.npz") as x, np.load(b / "support.npz") as y:
            for k in ("lot", "eligible", "positive"):
                np.testing.assert_array_equal(x[k], y[k])
            group = x["lot"]
            n = x["eligible"]
            total = x["positive"].sum()
        w = resampling.indices(p, group.max() + 1)
        info = {(m["method"], m["seed"]): m for d in (a, b) for m in read(d / "summary.json")}
        for k in ROWS:
            folder = a if k in BASE else b
            source = BASE.get(k, k)
            for s in SEEDS:
                with np.load(folder / f"{source}_{s}.npz") as z:
                    t = scores.summary(z["hist"])
                    assert (
                        t["miss"] == z["actual"].sum()
                        and t["pos"] == total
                        and z["hist"].sum() == n.sum()
                    )
                    t["within"] = z["within"].sum() / total
                    e = resampling.lotmean(group, n, z["residual"])
                    np.testing.assert_allclose(e, z["lot_error"], atol=1e-11, rtol=0)
                    t["mae"] = np.mean(abs(e))
                    t["bias"] = e.mean()
                    curve = resampling.replay(z, w)
                    np.testing.assert_allclose(curve[0], t["r1"], rtol=0, atol=1e-13)
                    ranks[p, s, k] = 100 * curve
                    rq = info[source, s]
                    for name in METRICS:
                        np.testing.assert_allclose(t[name], rq[name], rtol=0, atol=1e-10)
                    results[p, s, k] = t
    summaries = []
    pairs = []
    for p in PANELS + ("equal",):
        panels = PANELS if p == "equal" else [p]
        for s in ("mean",) + SEEDS:
            seeds = SEEDS if s == "mean" else [s]

            def keys(k):
                return [(g, i, k) for i in seeds for g in panels]

            for k in ROWS:
                row = dict(panel=p, seed=s, arm=k)
                for metric in METRICS:
                    row[metric] = float(np.mean([results[q][metric] for q in keys(k)]))
                summaries.append(row)

            def ci(k):
                return np.mean([ranks[t] for t in keys(k)], axis=0)

            for left, right in [
                ("8_return_return", k) for k in ROWS[1:] if k != "8_return_return"
            ] + [
                ("8_return_return", "8_omit_omit"),
                ("8_return_omit", "8_omit_omit"),
                ("8_counts_counts", "8_omit_omit"),
                ("8_counts_omit", "8_omit_omit"),
                ("8_return_omit", "8_counts_omit"),
                ("8_counts_counts", "8_counts_omit"),
                ("8_return_counts", "8_return_omit"),
                ("8_omit_return", "8_omit_omit"),
            ]:
                value, lo, hi = resampling.interval(ci(left) - ci(right), 0.95)
                pairs.append(
                    dict(
                        panel=p,
                        seed=s,
                        left=left,
                        right=right,
                        points=value,
                        low95=lo,
                        high95=hi,
                    )
                )
    savecsv(root / "reports/mechanism.csv", summaries)
    savecsv(root / "reports/mechanism_contrasts.csv", pairs)
    for t in summaries:
        if t["panel"] == "equal" and t["seed"] == "mean":
            print(
                t["arm"],
                *[round(t[k] * 100, 4) for k in ("r1", "within", "ap", "dice")],
                round(t["mae"], 3),
            )
    print(len(summaries), len(pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
