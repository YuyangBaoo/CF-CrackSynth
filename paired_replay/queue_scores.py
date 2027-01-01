"""Reproduce both review queues on fixed stored masks. Python 3.12 and NumPy 2.x."""

import argparse
import json
from pathlib import Path

import numpy as np
from equal_lists import combined
from numpy.testing import assert_array_equal as eq
from replay import HERE, SURVEYS, check, estimate, weights

LABELS = ("all", "area", "decoder_first", "update_first")
PAIRS = (
    ("area", "all"),
    ("update_first", "all"),
    ("update_first", "decoder_first"),
    ("update_first", "area"),
    ("decoder_first", "all"),
    ("update_rest", "decoder_rest"),
)


def review(a, bootstrap):
    lot = a["lot"].astype("i8")
    n = 1 + int(lot.max())
    x = a["queue"].astype("i8")
    assert x.shape == (3, len(lot), 4, 4) and x.min() >= 0
    eq(x[:, :, 0], a["op_all"])
    eq(x[:, :, 1], a["op_area"])
    rest = x[:, :, :2] - x[:, :, 2:]
    assert rest.min() >= 0
    x = np.concatenate([x, rest], 2)
    assert (
        (x[..., 2] <= x[..., 3]).all()
        and (x[..., 0] <= a["positive"][None, :, None]).all()
        and (x[..., 1] <= a["negative"][None, :, None]).all()
    )

    def grp(v):
        out = np.zeros((n,) + v.shape[1:], np.float64)
        np.add.at(out, lot, v)
        return out

    w = bootstrap(n)
    pos, neg, N = [w @ grp(q) for q in (a["positive"], a["negative"], np.ones_like(lot))]
    assert min(np.min(y) for y in (pos, neg, N)) > 0
    b = grp(x.mean(0))
    all_scores = {}
    for j, m in enumerate([*LABELS, "decoder_rest", "update_rest"]):
        t, f, fr, nr = (w @ b[:, j]).T
        all_scores[m] = {
            "recall": 100 * t / pos,
            "FPR": 100 * f / neg,
            "false_regions": fr / N,
            "list_size": nr / N,
            "TP_1e4": 1.0e4 * t / (pos + neg),
            "FP_1e4": 1.0e4 * f / (pos + neg),
        }
    for test, base in PAIRS:
        all_scores[test + "-" + base] = {
            s: all_scores[test][s] - all_scores[base][s] for s in all_scores[test]
        }
    return all_scores


def run(folder, bootstrap):
    result = {}
    for design, sets in SURVEYS.items():
        scores = {}
        for k in sets:
            with np.load(folder / design / (k + ".npz"), allow_pickle=False) as a:
                scores[k] = review(a, lambda n, k=k: bootstrap(k, n))
        scores["mean"] = combined(list(scores.values()))
        result[design] = {
            p: {m: {x: estimate(v) for x, v in d.items()} for m, d in r.items()}
            for p, r in scores.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("recalculated"))
    args = parser.parse_args()
    check()
    args.out.mkdir(parents=True, exist_ok=True)
    a = run(HERE / "counts", lambda k, n: weights(k, n, False))
    (args.out / "queue_scores.json").write_text(json.dumps(a, allow_nan=False, indent=1))
    for phase, p in a.items():
        for arm in [
            "all",
            "area",
            "decoder_first",
            "update_first",
            "update_first-all",
            "update_first-decoder_first",
            "update_rest",
        ]:
            z = p["mean"][arm]
            print(
                phase,
                arm,
                "recall, FPR, false and total components",
                *[round(z[k][0], 5) for k in ["recall", "FPR", "false_regions", "list_size"]],
            )


if __name__ == "__main__":
    main()
