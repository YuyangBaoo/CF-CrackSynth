"""Paired component review with band ties. The map is never edited."""

from __future__ import annotations

import numpy as np


def select_bands(tensor, budget):
    # Columns N, wholly false components, true positives, false pixels, isolated false pixels.
    assert tensor.shape[-2:] == (6, 5)
    count = tensor[..., 0].astype("i8")
    cumulative = np.cumsum(count[..., ::-1], axis=-1)[..., ::-1]
    before = cumulative - count
    take = np.maximum(0, np.minimum(count, budget[..., None] - before))
    np.testing.assert_array_equal(take.sum(-1), budget)
    share = take / np.maximum(count, 1)
    seen = (tensor * share[..., None]).sum(-2)
    np.testing.assert_allclose(seen[..., 0], budget, atol=1.0e-7, rtol=0)
    return seen


def comparison(a, w, arm, scope="lot"):
    lot = a["lot"]
    nl = int(lot.max()) + 1

    def group(v):
        out = np.zeros((nl,) + v.shape[1:], dtype=v.dtype)
        np.add.at(out, lot, v)
        return out

    one = scope == "photo"

    def get(m):
        x = a["sizes_" + m].transpose(1, 0, 2, 3)
        return x if one else group(x)

    x, y = get("all"), get(arm)
    budget = np.minimum(x[..., 0].sum(-1), y[..., 0].sum(-1))
    if scope == "lot5" or scope == "lot6":
        budget = np.minimum(budget, int(scope[-1]) * np.bincount(lot)[:, None])
    elif scope not in ["lot", "photo"]:
        raise ValueError(scope)
    positive = w @ group(a["positive"])
    negative = w @ group(a["negative"])
    n = w @ np.bincount(lot)

    def eval_one(z):
        v = select_bands(z, budget)
        if one:
            v = group(v)
        u = w @ v.mean(axis=1)
        return {
            "list_size": u[:, 0] / n,
            "false_regions": u[:, 1] / n,
            "recall": 100 * u[:, 2] / positive,
            "FPR": 100 * u[:, 3] / negative,
            "false_part": 100 * u[:, 1] / u[:, 0],
            "unrelated_FPR": 100 * u[:, 4] / negative,
            "regions_without_cap": (
                w @ (group(z[..., 0].sum(-1)) if one else z[..., 0].sum(-1))
            ).mean(1)
            / n,
        }

    ref = eval_one(x)
    test = eval_one(y)
    np.testing.assert_allclose(ref["list_size"], test["list_size"], rtol=0, atol=1.0e-9)
    return {"all": ref, arm: test, arm + "-all": {k: test[k] - ref[k] for k in ref}}


def combined(panels):
    return {
        m: {i: np.mean([v[m][i] for v in panels], 0) for i in row} for m, row in panels[0].items()
    }


def quantify(panels, bootstrap, summary, folder):
    from pathlib import Path

    result = {}
    for tag, pans in panels.items():
        out = result[tag] = {}
        for k in pans:
            with np.load(Path(folder) / tag / (k + ".npz"), allow_pickle=False) as z:
                a = {
                    nm: z[nm]
                    for nm in [
                        "lot",
                        "positive",
                        "negative",
                        "sizes_all",
                        "sizes_area",
                        "sizes_return",
                    ]
                }
            w = bootstrap(k, int(a["lot"].max() + 1))
            for arm in ["area", "return"]:
                for location in ("lot", "photo", "lot5", "lot6"):
                    s = arm + "_" + location
                    out.setdefault(s, {})[k] = comparison(a, w, arm, location)
        for key, section in out.items():
            section["mean"] = combined(list(section.values()))
            out[key] = {
                panel: {m: {k: summary(v) for k, v in row.items()} for m, row in g.items()}
                for panel, g in section.items()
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
    result = quantify(SURVEYS, lambda k, n: weights(k, n, False), estimate, HERE / "counts")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "equal_lists.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    for tag in result:
        print(
            tag,
            "other-photo rule, common lot length",
            "difference in false components per photo, recall points, FPR points",
        )
        report = result[tag]["area_lot"]["mean"]["area-all"]
        print(*[np.round(report[k], 5).tolist() for k in ["false_regions", "recall", "FPR"]])
