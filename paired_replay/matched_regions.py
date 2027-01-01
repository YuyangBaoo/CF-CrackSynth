"""Secondary score diagnostic at matched counts of wholly false components."""

import numpy as np
from equal_lists import combined


def evaluate_one(rows, cap):
    # For each lot and fit, include a high-area prefix in expectation.
    count = rows[..., 1].astype("i8")
    prior = np.cumsum(count[..., ::-1], -1)[..., ::-1] - count
    use = np.where(
        prior + count <= cap[..., None],
        1.0,
        np.maximum(0.0, cap[..., None] - prior) / np.maximum(count, 1),
    )
    # All groups in a tied size band have the same probability, including true groups.
    # No band below a partially selected band is allowed.
    assert np.all((use >= 0) & (use <= 1)) and np.all(np.diff(use, axis=-1) >= 0.0)
    got = np.sum(rows * use[..., None], axis=-2)
    np.testing.assert_allclose(got[..., 1], cap, atol=1.0e-7, rtol=0)
    return got


def lot_compare(a, fit_weights, arm, ceiling):
    lot = a["lot"]
    n = int(lot.max()) + 1

    def grouping(x):
        result = np.zeros((n,) + x.shape[1:], dtype=x.dtype)
        np.add.at(result, lot, x)
        return result

    perlot = np.bincount(lot)
    positive, negative, photographs = [
        fit_weights @ grouping(q) for q in (a["positive"], a["negative"], np.ones_like(lot))
    ]
    x, y = [grouping(a["sizes_" + m].transpose(1, 0, 2, 3)) for m in ("all", arm)]
    cap = np.minimum(x[..., 1].sum(-1), y[..., 1].sum(-1))
    if ceiling is not None:
        cap = np.minimum(cap, perlot[:, None] * ceiling)

    def score(q):
        count = evaluate_one(q, cap)
        u = fit_weights @ count.mean(1)
        return {
            "false_regions": u[:, 1] / photographs,
            "list_size": u[:, 0] / photographs,
            "recall": 100 * u[:, 2] / positive,
            "FPR": 100 * u[:, 3] / negative,
        }

    b = score(x)
    c = score(y)
    np.testing.assert_allclose(b["false_regions"], c["false_regions"], atol=1.0e-9, rtol=0)
    return {"all": b, arm: c, arm + "-all": {k: c[k] - b[k] for k in b}}


def execute(folder, surveys, bootstrap, interval):
    result = {}
    for key, panels in surveys.items():
        result[key] = {}
        for k in panels:
            with np.load(folder / key / (k + ".npz"), allow_pickle=False) as d:
                a = {
                    i: d[i]
                    for i in [
                        "lot",
                        "sizes_all",
                        "sizes_area",
                        "sizes_return",
                        "positive",
                        "negative",
                    ]
                }
            w = bootstrap(k, int(a["lot"].max()) + 1)
            for arm in ("area", "return"):
                for cap in (5, 6, None):
                    name = arm + "_" + (str(cap) if cap else "max")
                    result[key].setdefault(name, {})[k] = lot_compare(a, w, arm, cap)
        for name, trial in result[key].items():
            trial["mean"] = combined(list(trial.values()))
            result[key][name] = {
                k: {
                    arm: {metric: interval(v) for metric, v in q.items()}
                    for arm, q in entry.items()
                }
                for k, entry in trial.items()
            }
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from replay import HERE, SURVEYS, check, estimate, weights

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("recalculated"))
    args = p.parse_args()
    check()
    args.out.mkdir(parents=True, exist_ok=True)
    d = execute(HERE / "counts", SURVEYS, lambda k, n: weights(k, n, False), estimate)
    (args.out / "matched_regions.json").write_text(json.dumps(d, allow_nan=False, indent=1))
    for design, sets in d.items():
        for key, r in sets.items():
            a = key.split("_")[0]
            q = r["mean"]
            z = q[a + "-all"]
            print(
                design,
                key,
                "FP regions {:0.4f}".format(q[a]["false_regions"][0]),
                "recall gain",
                np.round(z["recall"], 4).tolist(),
                "FPR change {:.4f}".format(z["FPR"][0]),
                "list size change {:.4f}".format(z["list_size"][0]),
            )
