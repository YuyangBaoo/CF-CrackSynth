"""Conditional reconstruction of missed-pixel estimation error on unaltered full maps."""

import argparse
import json
from pathlib import Path

import numpy as np
from equal_lists import combined
from replay import HERE, SURVEYS, check, estimate, weights


def evaluate(a, seg, w):
    lot = a["lot"].astype("i8")
    unit = np.bincount(lot, weights=a["audit_denom"])
    actual = a["positive"][None, :] - a["op_" + seg][..., 0]
    pred = a["audit_" + seg]
    assert actual.shape == pred.shape and np.all(actual >= 0) and np.isfinite(pred).all()
    err = np.stack([np.bincount(lot, weights=x) for x in (pred - actual)]) * 10000 / unit
    return {"mae": w @ np.abs(err).mean(0) / len(unit), "bias": w @ err.mean(0) / len(unit)}


def audit(folder):
    result = {}
    for task, panels in SURVEYS.items():
        scores = {}
        for k in panels:
            with np.load(folder / task / (k + ".npz"), allow_pickle=False) as a:
                w = weights(k, int(a["lot"].max()) + 1, False)
                arms = ["return", "area"] + (["all"] if task == "first" else [])
                row = {name: evaluate(a, name, w) for name in arms}
                for ref in arms:
                    for name in arms:
                        if ref == name or ref == "area" or name == "all":
                            continue
                        row[name + "-" + ref] = {
                            t: row[name][t] - row[ref][t] for t in ("mae", "bias")
                        }
            scores[k] = row
        scores["mean"] = combined(list(scores.values()))
        result[task] = {
            k: {m: {name: estimate(v) for name, v in row.items()} for m, row in d.items()}
            for k, d in scores.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("recalculated"))
    opt = parser.parse_args()
    check()
    opt.out.mkdir(parents=True, exist_ok=True)
    d = audit(HERE / "counts")
    (opt.out / "audit.json").write_text(json.dumps(d, indent=1, allow_nan=False))
    for task, p in d.items():
        for m, a in p["mean"].items():
            print(task, m, "lot MAE per 10,000", np.round(a["mae"], 5).tolist())
